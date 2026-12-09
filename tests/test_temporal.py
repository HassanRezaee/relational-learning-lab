import numpy as np
import pandas as pd
import pytest
from relational_lab.temporal import build_snapshot, split_days, label_subset, prepare, RELATIONS


def assert_inputs_equal(a,b):
    assert a.ids==b.ids and a.actor_ids==b.actor_ids
    np.testing.assert_array_equal(a.query_index,b.query_index)
    np.testing.assert_array_equal(a.tabular,b.tabular)
    for k in a.x: np.testing.assert_array_equal(a.x[k],b.x[k])
    for k in a.edges: np.testing.assert_array_equal(a.edges[k],b.edges[k])


def test_future_rows_cannot_influence_features(events):
    t=56; mutated=events.copy();m=mutated.day>t
    mutated.loc[m,"outcome"]=1-mutated.loc[m,"outcome"]
    mutated.loc[m,"item"]="future_only";mutated.loc[m,"context"]="new_context";mutated.loc[m,"signal"]=2.9
    assert_inputs_equal(build_snapshot(events,t,28),build_snapshot(mutated,t,28))


def test_same_day_labels_and_relationships_not_features(events):
    t=56;mutated=events.copy();m=mutated.day==t
    mutated.loc[m,"outcome"]=1-mutated.loc[m,"outcome"]
    mutated.loc[m,"item"]="unknown_current_item";mutated.loc[m,"context"]="unknown_current_context";mutated.loc[m,"signal"]=3
    a,b=build_snapshot(events,t,28),build_snapshot(mutated,t,28)
    assert_inputs_equal(a,b);np.testing.assert_array_equal(a.labels,1-b.labels)


def test_history_window_and_edge_integrity(events):
    t=56;s=build_snapshot(events,t,28)
    assert s.history_days.min()>=t-28 and s.history_days.max()<t
    for r in RELATIONS:
        e=s.edges[r]; assert e.shape==(2,len(s.history_days))
        assert e[0].max()<len(s.x[r[0]]) and e[1].max()<len(s.x[r[1]])
        np.testing.assert_array_equal(e[::-1],s.edges[r[::-1]])


def test_order_independent(events):
    assert_inputs_equal(build_snapshot(events,56,28),build_snapshot(events.sample(frac=1,random_state=1),56,28))


def test_no_history_cold_start(events):
    s=build_snapshot(events,0,28)
    assert len(s.history_days)==0 and s.x["actor"].shape[0]==len(s.labels)
    assert all(e.shape==(2,0) for e in s.edges.values())
    assert np.isfinite(s.tabular).all()


def test_new_actor_only_root(events):
    e=events.copy(); i=e.index[e.day==56][0]; e.loc[i,"actor"]="never_seen"
    s=build_snapshot(e,56,28);j=s.actor_ids.index("never_seen");idx=s.query_index[j]
    assert idx not in s.edges[("event","actor")][1]
    np.testing.assert_array_equal(s.x["actor"][idx],[0,.5,0,1,.5])


def test_split_chronology(splits):
    assert splits["train"][-1].day<splits["val"][0].day<splits["test"][0].day
    ids=[set(x for s in ss for x in s.ids) for ss in splits.values()]
    assert not ids[0]&ids[1] and not ids[0]&ids[2] and not ids[1]&ids[2]


def test_explicit_cutoffs(events):
    split=split_days(events.day,3,70,98)
    assert max(split["train"])<70 and min(split["val"])==70 and min(split["test"])==98

@pytest.mark.parametrize("args", [(0,None,None),(3,98,70),(3,70,None),(100,None,None)])
def test_bad_split(events,args):
    with pytest.raises(ValueError): split_days(events.day,*args)


def test_nested_label_subsets(splits):
    tr=splits["train"];previous=None
    for fraction in (.05,.1,.25,.5,1.):
        subset=label_subset(tr,fraction,21); assert sum(map(len,subset))==max(1,int(sum(len(s.labels) for s in tr)*fraction))
        if previous is not None:
            assert all(set(a)<=set(b) for a,b in zip(previous,subset))
        previous=subset


def test_late_test_outcomes_not_training_inputs(events):
    original=prepare(events,28,3);t=original["test"][0].day
    updated=events.copy();updated.loc[updated.day>=t,"outcome"]=1-updated.loc[updated.day>=t,"outcome"]
    new=prepare(updated,28,3)
    for split in ("train","val"):
        for a,b in zip(original[split],new[split]):
            assert_inputs_equal(a,b);np.testing.assert_array_equal(a.labels,b.labels)
