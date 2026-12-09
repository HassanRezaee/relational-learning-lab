"""Fit only on train labels; use validation log loss for neural checkpoints."""
from dataclasses import dataclass
from time import perf_counter
import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from .models import GraphBatch, RelationalNet, TabularMLP
from .temporal import FEATURE_NAMES, label_subset

BASELINES = ("logistic", "xgboost", "lightgbm", "mlp")
GRAPH_MODELS = ("sage", "attention", "sage_masked", "sage_no_item", "sage_no_context")
MODELS = BASELINES + GRAPH_MODELS


@dataclass
class FitResult:
    predictions: np.ndarray
    train_seconds: float
    infer_seconds: float
    train_labels: int
    params: int | None
    val_loss: float | None
    best_epoch: int | None
    pretrain_loss: float | None


def flat(snapshots, masks=None):
    masks = masks if masks is not None else [np.arange(len(s.labels)) for s in snapshots]
    return np.concatenate([s.tabular[i] for s,i in zip(snapshots,masks)]), np.concatenate([s.labels[i] for s,i in zip(snapshots,masks)])


def fit_predict(name, splits, fraction=1., seed=11, epochs=8, hidden=32, layers=2,
                pretrain_epochs=2, device="cpu") -> FitResult:
    if name not in MODELS or epochs < 1 or hidden < 1 or layers < 1:
        raise ValueError("Invalid model/config")
    torch.manual_seed(seed)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    train, val, test = (splits[k] for k in ("train", "val", "test"))
    masks = label_subset(train, fraction, seed)
    X, y = flat(train, masks)
    if len(np.unique(y)) != 2:
        raise ValueError("Training subset must contain both classes")
    Xv, yv = flat(val)
    Xt, _ = flat(test)
    start = perf_counter()
    if name in ("logistic", "xgboost", "lightgbm"):
        if name == "logistic":
            scaler = StandardScaler().fit(X)
            model = LogisticRegression(max_iter=1000, random_state=seed).fit(scaler.transform(X), y)
            predict = lambda z: model.predict_proba(scaler.transform(z))[:,1]
        elif name == "xgboost":
            model = XGBClassifier(n_estimators=160,max_depth=4,learning_rate=.06,subsample=.9,colsample_bytree=.9,
                                  tree_method="hist", n_jobs=1,random_state=seed,eval_metric="logloss").fit(X,y)
            predict = lambda z: model.predict_proba(z)[:,1]
        else:
            model = LGBMClassifier(n_estimators=160, num_leaves=15, learning_rate=.06, min_child_samples=15,
                                   verbosity=-1,n_jobs=1,random_state=seed,deterministic=True,force_col_wise=True).fit(
                                       pd.DataFrame(X,columns=FEATURE_NAMES),y)
            predict = lambda z: model.predict_proba(pd.DataFrame(z,columns=FEATURE_NAMES))[:,1]
        train_time = perf_counter()-start
        t = perf_counter(); p = predict(Xt); elapsed = perf_counter()-t
        return FitResult(p,train_time,elapsed,len(y),None,None,None,None)
    criterion = nn.BCEWithLogitsLoss()
    def tensor(a): return torch.as_tensor(a, dtype=torch.float32, device=device)
    graph = name in GRAPH_MODELS
    if graph:
        excluded = "item" if name == "sage_no_item" else "context" if name == "sage_no_context" else None
        model = RelationalNet(hidden, layers, attention=name=="attention", exclude=excluded).to(device)
        gt, gv, gs = [[GraphBatch.from_snapshot(s,device) for s in seq] for seq in (train,val,test)]
        batches = [(g, g.y, torch.as_tensor(mask,device=device)) for g,mask in zip(gt,masks) if len(mask)]
        val_batches, test_batches = gv, gs
        val_y = tensor(yv)
    else:
        scaler = StandardScaler().fit(X)
        model = TabularMLP(X.shape[1],hidden).to(device)
        tx, ty = tensor(scaler.transform(X)), tensor(y)
        batches = [(tx, ty, None)]
        val_batches, test_batches = [tensor(scaler.transform(Xv))], [tensor(scaler.transform(Xt))]
        val_y = tensor(yv)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
    rng = np.random.default_rng(seed)
    ssl = None
    if name == "sage_masked":
        if pretrain_epochs < 1: raise ValueError("Masked model requires pretraining")
        for _ in range(pretrain_epochs):
            losses = []
            for idx in rng.permutation(len(gt)):
                g = gt[idx]; n = len(g.x["event"])
                if n == 0: continue
                mask = torch.as_tensor(rng.choice(n,size=max(1,int(.2*n)),replace=False),device=device)
                optimizer.zero_grad(set_to_none=True)
                loss = model.masked_signal_loss(g,mask); loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
            if not losses: raise ValueError("No historical events for pretraining")
            ssl = float(np.mean(losses))
        optimizer = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
    best_loss, best_epoch, best_state = float("inf"), None, None
    for epoch in range(1,epochs+1):
        model.train()
        if graph:
            iterable = (batches[i] for i in rng.permutation(len(batches)))
        else:
            iterable = ((tx[i],ty[i],None) for i in np.array_split(rng.permutation(len(y)),max(1,int(np.ceil(len(y)/256)))))
        for inp, target, ix in iterable:
            optimizer.zero_grad(set_to_none=True)
            logits = model(inp)
            if ix is not None: logits, target = logits[ix], target[ix]
            loss = criterion(logits,target); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            vl = float(criterion(torch.cat([model(g) for g in val_batches]),val_y))
        if vl < best_loss:
            best_loss, best_epoch, best_state = vl, epoch, copy.deepcopy(model.state_dict())
    if best_state is None: raise RuntimeError("Training failed to produce a finite validation checkpoint")
    model.load_state_dict(best_state); model.eval()
    if device.startswith("cuda"): torch.cuda.synchronize()
    train_time = perf_counter()-start
    t = perf_counter()
    with torch.no_grad():
        p = torch.sigmoid(torch.cat([model(g) for g in test_batches])).cpu().numpy()
    if device.startswith("cuda"): torch.cuda.synchronize()
    elapsed = perf_counter()-t
    return FitResult(p,train_time,elapsed,len(y),sum(p.numel() for p in model.parameters()),best_loss,best_epoch,ssl)
