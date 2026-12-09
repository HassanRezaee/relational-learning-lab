"""Chronological split and immutable, cutoff-specific historical snapshots."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .data import validate_events

TYPES = ("actor", "item", "context", "event")
RELATIONS = tuple(("event", k) for k in TYPES[:3]) + tuple((k, "event") for k in TYPES[:3])
FEATURE_NAMES = [f"{prefix}_{stat}" for prefix in ("actor", "item_neighbors", "context_neighbors")
                 for stat in ("log_count", "rate", "mean_signal", "recency", "recent_rate")]


@dataclass(frozen=True)
class Snapshot:
    day: int
    ids: tuple[str, ...]
    actor_ids: tuple[str, ...]
    labels: np.ndarray
    query_index: np.ndarray
    x: dict[str, np.ndarray]
    edges: dict[tuple[str, str], np.ndarray]
    tabular: np.ndarray
    history_days: np.ndarray


def split_days(days, warmup: int = 6, val_day: int | None = None, test_day: int | None = None):
    days = np.sort(np.unique(days))
    if warmup < 1 or len(days) - warmup < 5:
        raise ValueError("Need warmup and at least five evaluation timestamps")
    dates = days[warmup:]
    if (val_day is None) != (test_day is None):
        raise ValueError("Specify both validation and test boundaries, or neither")
    if val_day is None:
        val_day, test_day = int(dates[int(.6*len(dates))]), int(dates[int(.8*len(dates))])
    if val_day >= test_day:
        raise ValueError("Validation must precede test")
    groups = {"train": dates[dates < val_day], "val": dates[(dates >= val_day) & (dates < test_day)], "test": dates[dates >= test_day]}
    if any(len(g) == 0 for g in groups.values()):
        raise ValueError("Empty chronological split")
    return groups


def _entity_features(h: pd.DataFrame, key: str, ids: list[str], day: int, lookback: int) -> np.ndarray:
    # A no-history entity has zero count, neutral rate and maximum age.
    x = np.tile(np.array([0, .5, 0, 1, .5], dtype=np.float32), (len(ids), 1))
    if h.empty:
        return x
    g = h.groupby(key, sort=False).agg(n=("outcome", "size"), y=("outcome", "mean"), s=("signal", "mean"), last=("day", "max"))
    recent = h[h.day >= day - max(1, lookback//2)].groupby(key).outcome.mean()
    a = g.reindex(ids)
    known = a.n.notna().to_numpy()
    x[known, 0] = np.log1p(a.n.to_numpy()[known])
    x[known, 1] = a.y.to_numpy()[known]
    x[known, 2] = a.s.to_numpy()[known]
    x[known, 3] = (day - a["last"].to_numpy()[known]) / lookback
    x[:, 4] = recent.reindex(ids).fillna(.5).to_numpy()
    return x


def build_snapshot(events: pd.DataFrame, day: int, lookback: int) -> Snapshot:
    """All graph edges and engineered features use only [day-lookback, day).

    Query membership is supplied by the target task (conditional on participation).
    The current row is used for actor identifier, event identifier and label ONLY.
    """
    if lookback <= 0:
        raise ValueError("lookback must be positive")
    query = events[events.day == day].sort_values("event_id")
    if query.empty:
        raise ValueError("No target rows on prediction day")
    h = events[(events.day < day) & (events.day >= day-lookback)].sort_values("event_id")
    keys = {k: sorted(h[k].unique().tolist()) for k in TYPES[:3]}
    keys["actor"] = sorted(set(keys["actor"]) | set(query.actor))
    idx = {k: {v: i for i, v in enumerate(keys[k])} for k in TYPES[:3]}
    x = {k: _entity_features(h, k, keys[k], day, lookback) for k in TYPES[:3]}
    # Historical event data only; fourth channel reserved for SSL masking.
    x["event"] = np.column_stack([h.outcome.to_numpy(), h.signal.to_numpy(),
                                  (day-h.day.to_numpy())/lookback, np.zeros(len(h))]).astype(np.float32)
    edges = {}
    for k in TYPES[:3]:
        pair = np.stack([np.arange(len(h), dtype=np.int64), h[k].map(idx[k]).to_numpy(dtype=np.int64)])
        edges[("event", k)] = pair
        edges[(k, "event")] = pair[::-1].copy()
    qidx = query.actor.map(idx["actor"]).to_numpy(dtype=np.int64)
    # A strong relational tabular baseline uses precisely the same history:
    # event-weighted mean of neighboring item/context summary features.
    flat = [x["actor"][qidx]]
    actor_idx = edges[("event", "actor")][1]
    for k in ("item", "context"):
        sums = np.zeros((len(keys["actor"]), 5), dtype=np.float32)
        counts = np.zeros(len(keys["actor"]), dtype=np.float32)
        np.add.at(sums, actor_idx, x[k][edges[("event", k)][1]])
        np.add.at(counts, actor_idx, 1)
        pooled = np.tile(np.array([0, .5, 0, 1, .5], dtype=np.float32), (len(counts), 1))
        mask = counts > 0
        pooled[mask] = sums[mask] / counts[mask, None]
        flat.append(pooled[qidx])
    return Snapshot(int(day), tuple(query.event_id), tuple(query.actor), query.outcome.to_numpy(dtype=np.float32),
                    qidx, x, edges, np.concatenate(flat, axis=1), h.day.to_numpy(dtype=np.int64))


def prepare(events, lookback=56, warmup=6, val_day=None, test_day=None):
    events = validate_events(events)
    split = split_days(events.day, warmup, val_day, test_day)
    return {k: [build_snapshot(events, int(d), lookback) for d in ds] for k, ds in split.items()}


def label_subset(snapshots, fraction: float, seed: int):
    """Nested, deterministic subsets of TRAIN labels; histories remain available."""
    if not 0 < fraction <= 1:
        raise ValueError("Training fraction must be in (0, 1]")
    n = sum(len(s.labels) for s in snapshots)
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.permutation(n)[:max(1, int(n*fraction))])
    masks = []
    offset = 0
    for s in snapshots:
        masks.append(np.flatnonzero(np.isin(np.arange(offset, offset+len(s.labels)), indices)))
        offset += len(s.labels)
    return masks
