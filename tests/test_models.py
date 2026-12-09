import numpy as np
import pytest
import torch
from relational_lab.models import GraphBatch, RelationalNet, segment_mean, segment_softmax
from relational_lab.temporal import build_snapshot
from relational_lab.train import fit_predict,MODELS


def test_segment_mean():
    x=torch.tensor([[2.,4.],[4.,6.],[9.,1.]])
    out=segment_mean(x,torch.tensor([0,0,2]),4)
    torch.testing.assert_close(out,torch.tensor([[3.,5.],[0.,0.],[9.,1.],[0.,0.]]))


def test_segment_softmax_stable():
    values=torch.tensor([1000.,999.,-999.,0.],requires_grad=True);dest=torch.tensor([0,0,2,2]);w=segment_softmax(values,dest,4)
    assert torch.isfinite(w).all();torch.testing.assert_close(torch.stack([w[:2].sum(),w[2:].sum()]),torch.ones(2));w[0].backward();assert torch.isfinite(values.grad).all()

@pytest.mark.parametrize("attention", [False,True])
def test_graph_cold_start(events,attention):
    batch=GraphBatch.from_snapshot(build_snapshot(events,0,28));net=RelationalNet(hidden=8,attention=attention)
    out=net(batch);assert out.shape==batch.y.shape and torch.isfinite(out).all()
    out.sum().backward()

@pytest.mark.parametrize("excluded",["item","context"])
def test_ablation_removes_both_directions(splits,excluded):
    batch=GraphBatch.from_snapshot(splits["train"][0]);net=RelationalNet(hidden=8,exclude=excluded)
    assert all(excluded not in r for layer in net.layers for r in layer.relations)
    p=net(batch);changed={**batch.x,excluded:torch.randn_like(batch.x[excluded])*100}
    q=net(GraphBatch(changed,batch.edges,batch.roots,batch.y));torch.testing.assert_close(p,q)


def test_pretrain_does_not_mutate_inputs(splits):
    g=GraphBatch.from_snapshot(splits["train"][0]); net=RelationalNet(hidden=8)
    saved={k:v.clone() for k,v in g.x.items()};mask=torch.arange(min(5,len(g.x["event"])))
    loss=net.masked_signal_loss(g,mask);loss.backward();assert torch.isfinite(loss)
    for k in saved:torch.testing.assert_close(saved[k],g.x[k])

@pytest.mark.parametrize("model",MODELS)
def test_model_fit_smoke(model,splits):
    result=fit_predict(model,splits,seed=5,epochs=2,hidden=8,pretrain_epochs=1)
    assert len(result.predictions)==sum(len(s.labels) for s in splits["test"])
    assert np.isfinite(result.predictions).all() and ((result.predictions>=0)&(result.predictions<=1)).all()
    assert result.train_labels==sum(len(s.labels) for s in splits["train"])


def test_cpu_seed_reproducibility(splits):
    a=fit_predict("sage",splits,seed=8,epochs=2,hidden=8)
    b=fit_predict("sage",splits,seed=8,epochs=2,hidden=8)
    np.testing.assert_array_equal(a.predictions,b.predictions)
