"""Canonical event schema and reproducible dataset adapters.

An event is observed only after its timestamp. At prediction time the actor is
known, but the target event's item, context, signal and outcome are not.
"""
from pathlib import Path
import numpy as np
import pandas as pd

COLUMNS = ("event_id", "actor", "item", "context", "day", "outcome", "signal")


def validate_events(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(COLUMNS) - set(frame)
    if missing:
        raise ValueError(f"Missing event columns: {sorted(missing)}")
    e = frame.loc[:, COLUMNS].copy()
    if e.empty or e.isna().any().any():
        raise ValueError("Events must be nonempty and contain no missing fields")
    for k in COLUMNS[:4]:
        e[k] = e[k].astype(str)
        if (e[k].str.strip() == "").any():
            raise ValueError(f"Empty key in {k}")
    if e.event_id.duplicated().any() or e.duplicated(["actor", "day"]).any():
        raise ValueError("Duplicate event ID or multiple events for one actor/day")
    day = pd.to_numeric(e.day, errors="raise").to_numpy(dtype=float)
    outcome = pd.to_numeric(e.outcome, errors="raise").to_numpy(dtype=float)
    signal = pd.to_numeric(e.signal, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(day).all() or not np.equal(day, np.floor(day)).all():
        raise ValueError("day must be an integer number of days")
    if not np.isin(outcome, [0, 1]).all():
        raise ValueError("outcome must be binary")
    if not np.isfinite(signal).all() or (abs(signal) > 3).any():
        raise ValueError("signal must be finite and scaled to [-3, 3]")
    e["day"], e["outcome"], e["signal"] = day.astype(np.int64), outcome.astype(np.int64), signal.astype(np.float32)
    return e.sort_values(["day", "event_id"], kind="stable").reset_index(drop=True)


def synthetic_events(seed: int = 2026, actors: int = 128, periods: int = 60,
                     items: int = 32, contexts: int = 8) -> pd.DataFrame:
    """A relational panel with drifting shared item/context effects.

    One opportunity per active actor/week; the event is a success or failure.
    Latent variables are never returned as model features. No claim is made
    that this simulation represents any actual enterprise dataset.
    """
    if actors < 4 or periods < 12 or items < 2 or contexts < 2:
        raise ValueError("Synthetic dataset too small")
    rng = np.random.default_rng(seed)
    ability = rng.normal(0, .65, actors)
    item_effect = rng.normal(0, .9, items)
    ctx_effect = rng.normal(0, .45, contexts)
    preferences = rng.integers(items, size=(actors, 3))
    home = rng.integers(contexts, size=actors)
    rows = []
    for t in range(periods):
        item_effect = .91 * item_effect + rng.normal(0, .38, items)
        ctx_effect = .9 * ctx_effect + rng.normal(0, .18, contexts)
        drift = .4 * np.sin(t / 6)
        for a in range(actors):
            if rng.random() > .78:
                continue
            i = int(rng.choice(preferences[a])) if rng.random() < .9 else int(rng.integers(items))
            c = int(home[a]) if rng.random() < .84 else int(rng.integers(contexts))
            score = ability[a] + 1.2 * item_effect[i] + ctx_effect[c] + drift
            p = 1 / (1 + np.exp(-score))
            y = int(rng.random() < p)
            signal = float(np.clip(.45 * score + rng.normal(0, .7), -3, 3))
            rows.append((f"e{t:03d}-{a:04d}", f"a{a:04d}", f"i{i:03d}", f"c{c:03d}", 7*t, y, signal))
    return validate_events(pd.DataFrame(rows, columns=COLUMNS))


def f1_events(results: pd.DataFrame, races: pd.DataFrame,
              start_day: int | None = None, end_day: int | None = None) -> pd.DataFrame:
    """Independent F1 task: top-three finish for a participating driver.

    Use only historical result rows, including their historical grid position;
    join circuit/date via the race key. This is NOT a RelBench leaderboard task.
    Schema matches the Ergast-derived rel-f1 tables; fail on unexpected schema.
    """
    result_cols = ["resultId", "raceId", "driverId", "constructorId", "positionOrder", "grid"]
    race_cols = ["raceId", "circuitId", "date"]
    for df, cols, name in [(results, result_cols, "results"), (races, race_cols, "races")]:
        if not set(cols) <= set(df):
            raise ValueError(f"{name}: missing columns {sorted(set(cols)-set(df))}")
    r = results[result_cols].merge(races[race_cols], on="raceId", how="left", validate="many_to_one")
    if r.date.isna().any():
        raise ValueError("Missing race date or unresolved race foreign key; inspect source data")
    date = pd.to_datetime(r.date, utc=True, errors="raise")
    r["day"] = date.dt.tz_localize(None).to_numpy(dtype="datetime64[D]").astype(np.int64)
    if start_day is not None:
        r = r[r.day >= start_day]
    if end_day is not None:
        r = r[r.day < end_day]
    if r.empty or r.isna().any().any():
        raise ValueError("No eligible F1 rows, or null fields in selected range")
    position = pd.to_numeric(r.positionOrder, errors="raise")
    grid = pd.to_numeric(r.grid, errors="raise")
    if (position < 1).any() or (grid < 0).any() or not np.isfinite(grid).all():
        raise ValueError("Invalid result position or starting grid")
    # Fixed scaling, not fit on the full data. Grid zero remains distinct.
    signal = np.clip(grid.to_numpy(dtype=float)/10 - 1, -3, 3)
    return validate_events(pd.DataFrame({"event_id": r.resultId, "actor": r.driverId,
        "item": r.constructorId, "context": r.circuitId, "day": r.day,
        "outcome": (position <= 3).astype(int), "signal": signal}))


def f1_source_paths(root: Path) -> dict[str, Path]:
    """Resolve exactly one unambiguous source for each table."""
    paths = {}
    for name in ("results", "races"):
        candidates = [parent / (name + suffix)
                      for parent in (root, root / "db", root / "rel-f1" / "db")
                      for suffix in (".parquet", ".csv")]
        found = [p for p in candidates if p.is_file()]
        if len(found) != 1:
            raise ValueError(f"Expected one {name} CSV/parquet in {root}; found {found}")
        paths[name] = found[0]
    return paths


def load_f1(root: Path, start_day: int | None = None, end_day: int | None = None) -> pd.DataFrame:
    def read(path: Path) -> pd.DataFrame:
        return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)

    paths = f1_source_paths(root)
    return f1_events(read(paths["results"]), read(paths["races"]), start_day, end_day)


def download_f1(dest: Path, revision: str) -> Path:
    """Download only the two source tables; require a revision for provenance."""
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id="stanford-star/relbench-v1", repo_type="dataset",
                                  revision=revision, allow_patterns=["rel-f1/db/results.parquet", "rel-f1/db/races.parquet", "rel-f1/manifest.yaml"],
                                  local_dir=str(dest)))
