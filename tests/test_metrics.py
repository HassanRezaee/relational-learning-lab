import numpy as np
import pytest
from relational_lab.metrics import score, calibration_bins, paired_block_bootstrap


def test_perfect_auc():
    a=score([0,0,1,1],[.1,.2,.8,.9]);assert a["auroc"]==1 and a["ap"]==1 and a["brier"]<.03


def test_calibration_endpoint():
    a=calibration_bins([0,1],[0,1]); assert a[0]["bin"]==0 and a[1]["bin"]==9


def test_invalid_probabilities():
    with pytest.raises(ValueError): calibration_bins([0,1],[0,1.1])


def test_paired_identical_predictions():
    y=np.tile([0,1],6);p=np.tile([.2,.8],6);day=np.repeat(np.arange(6),2)
    a=paired_block_bootstrap(y,p,p,day,block=2,draws=40);assert a["delta_auroc"]==a["lower_95"]==a["upper_95"]==0


def test_paired_direction():
    y=np.tile([0,1],6);p=np.tile([.2,.8],6);day=np.repeat(np.arange(6),2)
    a=paired_block_bootstrap(y,p,1-p,day,block=2,draws=40);assert a["delta_auroc"]==a["lower_95"]==a["upper_95"]==1
