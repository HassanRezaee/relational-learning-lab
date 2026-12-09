import json
from pathlib import Path
import pandas as pd
import pytest
from relational_lab.experiment import run, read_config
from relational_lab.report import make_report


def test_complete_report_and_unique_fits(events,tmp_path):
    cfg=read_config(Path(__file__).resolve().parents[1]/"configs/smoke.json")
    cfg.update(models=["logistic","xgboost","sage"],ablations=["sage_no_item"],curve_models=["logistic","sage"],epochs=1,bootstrap_draws=10)
    run(events,cfg,tmp_path,{"name":"test fixture","kind":"synthetic","task":"fixture"},progress=lambda _:None)
    make_report(tmp_path)
    data=json.loads((tmp_path/"summary.json").read_text());assert data["metadata"]["unique_model_fits"]==6
    predictions=pd.read_csv(tmp_path/"predictions.csv.gz")
    assert not predictions.duplicated(["model","fraction","seed","event_id"]).any()
    assert "data:image/svg+xml;base64," in (tmp_path/"report.html").read_text()
    for name in ["performance","learning_curves","ablation","calibration","compute_tradeoff"]:assert (tmp_path/f"{name}.svg").is_file()
    with pytest.raises(FileExistsError):run(events,cfg,tmp_path,{},progress=lambda _:None)
