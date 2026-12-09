"""Probability metrics and paired temporal-block resampling."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, brier_score_loss


def calibration_bins(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    if len(y) != len(p) or not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid labels/probabilities")
    indices = np.minimum((p*bins).astype(int), bins-1)
    return [{"bin": i, "count": int(m.sum()), "predicted": float(p[m].mean()), "observed": float(y[m].mean())}
            for i in range(bins) if (m := indices == i).any()]


def score(y, p):
    y, p = np.asarray(y), np.asarray(p)
    if len(np.unique(y)) != 2:
        raise ValueError("Both classes required to compute AUROC")
    cal = calibration_bins(y, p)
    return {"auroc": float(roc_auc_score(y, p)), "ap": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "ece": float(sum(b["count"]*abs(b["predicted"]-b["observed"]) for b in cal)/len(y))}


def paired_block_bootstrap(y, a, b, day, block=3, draws=500, seed=123):
    """Resample contiguous timestamp blocks jointly, preserving pairing.

    a and b are [seeds, rows] predictions for the identical held-out examples.
    Estimand: mean across seeds of pooled AUROC difference. Circular blocks
    retain within-date and short-range dependence; intervals are descriptive,
    especially with few dates or persistent entity effects.
    """
    y, day, a, b = np.asarray(y), np.asarray(day), np.atleast_2d(a), np.atleast_2d(b)
    dates = np.unique(day)
    if len(y) != len(day) or a.shape != b.shape or a.shape[1] != len(y) or not 1 <= block <= len(dates) or draws < 1:
        raise ValueError("Invalid bootstrap inputs")
    by_date = [np.flatnonzero(day == d) for d in dates]
    rng = np.random.default_rng(seed)
    def delta(i):
        return np.mean([roc_auc_score(y[i], x[i])-roc_auc_score(y[i], z[i]) for x,z in zip(a,b)])
    obs = float(delta(np.arange(len(y))))
    estimates = []
    for _ in range(draws):
        starts = rng.integers(len(dates), size=int(np.ceil(len(dates)/block)))
        chosen = ((starts[:,None]+np.arange(block)) % len(dates)).ravel()[:len(dates)]
        i = np.concatenate([by_date[k] for k in chosen])
        if np.unique(y[i]).size == 2:
            estimates.append(delta(i))
    if not estimates:
        raise ValueError("No valid bootstrap resamples")
    return {"delta_auroc": obs, "lower_95": float(np.quantile(estimates,.025)), "upper_95": float(np.quantile(estimates,.975)),
            "block_dates": block, "test_dates": len(dates), "valid_draws": len(estimates), "requested_draws": draws}
