"""Run a registered experiment grid and persist predictions and provenance."""
from dataclasses import asdict
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter
from importlib.metadata import version
import numpy as np
import pandas as pd
import torch
from .data import validate_events
from .temporal import prepare
from .train import fit_predict
from .metrics import score, paired_block_bootstrap


def read_config(path):
    with open(path, encoding="utf-8") as f: return json.load(f)


def experiment_grid(cfg):
    primary = [("main",m,1.,s) for m in cfg["models"] for s in cfg["seeds"]]
    ablation = [("ablation",m,1.,s) for m in cfg["ablations"] for s in cfg["seeds"]]
    curves = [("curve",m,f,s) for m in cfg["curve_models"] for f in cfg["fractions"] for s in cfg["curve_seeds"]]
    return primary+ablation+curves


def key(m,f,s): return (m,float(f),int(s))


def run(events, cfg, out: Path, provenance: dict, val_day=None, test_day=None, device="cpu", progress=print):
    out.mkdir(parents=True, exist_ok=True)
    if (out/"summary.json").exists():
        raise FileExistsError(f"{out} already contains a completed experiment. Choose a new output directory.")
    torch.set_num_threads(cfg.get("threads",1))
    torch.use_deterministic_algorithms(device == "cpu")
    events = validate_events(events)
    start = perf_counter()
    splits = prepare(events,cfg["lookback_days"],cfg["warmup_dates"],val_day,test_day)
    build_seconds = perf_counter()-start
    test = splits["test"]
    test_y = np.concatenate([s.labels for s in test])
    test_days = np.concatenate([np.repeat(s.day,len(s.labels)) for s in test])
    test_ids = sum((s.ids for s in test),())
    actors = sum((s.actor_ids for s in test),())
    runs, predictions, cache = [], [], {}
    grid = experiment_grid(cfg)
    for study, model, fraction, seed in grid:
        k = key(model,fraction,seed)
        if k not in cache:
            progress(f"fit {model:16s} fraction={fraction:.2f} seed={seed}")
            cache[k] = fit_predict(model,splits,fraction,seed,cfg["epochs"],cfg["hidden"],cfg["layers"],cfg["pretrain_epochs"],device)
            p = cache[k].predictions
            predictions.append(pd.DataFrame({"model":model,"fraction":fraction,"seed":seed,"event_id":test_ids,
                "actor":actors,"day":test_days,"y":test_y.astype(int),"probability":p}))
        result = cache[k]
        row = asdict(result); row.pop("predictions")
        runs.append({"study":study,"model":model,"fraction":fraction,"seed":seed,**row,**score(test_y,result.predictions)})
    df = pd.DataFrame(runs)
    df.to_csv(out/"metrics.csv",index=False)
    pd.concat(predictions,ignore_index=True).to_csv(out/"predictions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    main = df[df.study=="main"]
    cols = ["auroc","ap","brier","log_loss","ece","train_seconds","infer_seconds"]
    stats = main.groupby("model",sort=False)[cols].agg(["mean","std"])
    summary_rows = []
    for name,row in stats.iterrows():
        summary_rows.append({"model":name,**{f"{metric}_{agg}":float(v) if np.isfinite(v) else None for (metric,agg),v in row.items()}})
    bootstrap = None
    if {"sage","xgboost"} <= set(cfg["models"]):
        a = np.stack([cache[key("sage",1,s)].predictions for s in cfg["seeds"]])
        b = np.stack([cache[key("xgboost",1,s)].predictions for s in cfg["seeds"]])
        bootstrap = paired_block_bootstrap(test_y,a,b,test_days,min(cfg.get("bootstrap_block_dates",3),len(test)),cfg.get("bootstrap_draws",500))
    split_info = {k:{"dates":len(ss),"first_day":ss[0].day,"last_day":ss[-1].day,"labels":int(sum(len(s.labels) for s in ss)),
                     "positive_rate":float(np.concatenate([s.labels for s in ss]).mean())} for k,ss in splits.items()}
    metadata = {"dataset":provenance,"event_rows":len(events),"actors":int(events.actor.nunique()),"items":int(events.item.nunique()),"contexts":int(events.context.nunique()),
                "event_sha256":hashlib.sha256(events.to_csv(index=False).encode()).hexdigest(),"config":cfg,"split":split_info,
                "unique_model_fits":len(cache),"preprocessing_seconds":build_seconds,"wall_seconds":perf_counter()-start,
                "environment":{"python":platform.python_version(),"platform":platform.platform(),"device":device,
                 **{p:version(p) for p in ["numpy","pandas","torch","scikit-learn","xgboost","lightgbm","matplotlib"]}}}
    summary = {"metadata":metadata,"primary":summary_rows,"paired_sage_minus_xgboost":bootstrap}
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return summary
