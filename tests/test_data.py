import numpy as np
import pandas as pd
import pytest
from relational_lab.data import validate_events, synthetic_events, f1_events, load_f1


def test_reproducible_generator():
    pd.testing.assert_frame_equal(synthetic_events(2,16,16,5,3),synthetic_events(2,16,16,5,3))
    assert not synthetic_events(2,16,16,5,3).equals(synthetic_events(3,16,16,5,3))

@pytest.mark.parametrize("column,value", [("day",1.5),("outcome",2),("signal",np.nan),("signal",4),("actor","")])
def test_invalid_input(events,column,value):
    data=events.copy();data[column]=data[column].astype(object);data.loc[0,column]=value
    with pytest.raises(ValueError): validate_events(data)


def test_duplicate_events(events):
    with pytest.raises(ValueError): validate_events(pd.concat([events,events.iloc[:1]]))


def test_duplicate_actor_date(events):
    e=events.iloc[:1].copy();e.event_id="different"
    with pytest.raises(ValueError): validate_events(pd.concat([events,e]))


def test_missing_column(events):
    with pytest.raises(ValueError): validate_events(events.drop(columns="context"))


def f1_fixture():
    results=pd.DataFrame({"resultId":[1,2,3],"raceId":[1,1,2],"driverId":[10,11,10],"constructorId":[4,5,4],"positionOrder":[2,4,1],"grid":[3,12,0]})
    races=pd.DataFrame({"raceId":[1,2],"circuitId":[2,3],"date":["2020-01-01","2020-01-08"]})
    return results,races


def test_f1_fixture_adapter(tmp_path):
    results,races=f1_fixture();out=f1_events(results,races)
    assert list(out.outcome)==[1,0,1]
    assert list(out.day)==[18262,18262,18269]
    assert list(out.actor)==["10","11","10"]
    assert np.allclose(out.signal,[-.7,.2,-1])
    results.to_csv(tmp_path/"results.csv",index=False);races.to_csv(tmp_path/"races.csv",index=False)
    pd.testing.assert_frame_equal(out,load_f1(tmp_path))


def test_f1_unresolved_race():
    r,q=f1_fixture();r.loc[0,"raceId"]=999
    with pytest.raises(ValueError): f1_events(r,q)


def test_f1_missing_field():
    r,q=f1_fixture()
    with pytest.raises(ValueError): f1_events(r.drop(columns="grid"),q)


def test_f1_date_bounds_filter_before_validation():
    r,q=f1_fixture();r.loc[2,"grid"]=-1
    out=f1_events(r,q,end_day=18269)
    assert len(out)==2 and out.day.max()==18262


def test_f1_ambiguous_sources(tmp_path):
    r,q=f1_fixture();r.to_csv(tmp_path/"results.csv",index=False);q.to_csv(tmp_path/"races.csv",index=False)
    (tmp_path/"db").mkdir();r.to_csv(tmp_path/"db/results.csv",index=False)
    with pytest.raises(ValueError,match="Expected one results"):load_f1(tmp_path)
