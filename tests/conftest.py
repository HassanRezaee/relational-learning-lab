import torch
import pytest
from relational_lab.data import synthetic_events
from relational_lab.temporal import prepare

@pytest.fixture(scope="session",autouse=True)
def one_thread():
    torch.set_num_threads(1)

@pytest.fixture(scope="session")
def events():
    return synthetic_events(seed=71,actors=24,periods=20,items=7,contexts=4)

@pytest.fixture(scope="session")
def splits(events):
    return prepare(events,lookback=28,warmup=3)
