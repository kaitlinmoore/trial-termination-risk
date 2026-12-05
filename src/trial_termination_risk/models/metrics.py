"""Validation metrics for the RQ1 models, written here and triangulated in tests.

Every metric takes labels `y` (0/1) and scores `p` (predicted probability of termination):

- `auroc`: probability that a random terminated trial outscores a random completed one,
  ties counting one half (the Mann-Whitney U statistic from average ranks).
- `auprc`: average precision, the step-wise area under the precision-recall curve
  (sum over distinct score thresholds of precision times the recall gained), the same
  definition scikit-learn's `average_precision_score` uses. A constant score gives the
  prevalence.
- `brier`: mean squared error of the probability.
- `log_loss`: mean negative log-likelihood, probabilities clipped to [1e-15, 1 - 1e-15].
- `capture_at(k)`: share of all terminations found in the top k fraction of trials by
  score. Ties at the cut-off are shared out in proportion (the expected capture if ties
  were broken at random), so a constant score captures exactly k.

`bootstrap_ci` resamples trials with replacement (1,000 resamples, fixed seed) and gives
percentile intervals; `paired_bootstrap_gap` uses the same resampled trials for two score
vectors, which is what makes a gap on the same trials paired, and
`paired_bootstrap_contrast` does the same for a weighted sum over several score vectors
(a difference between two gaps). `reliability` gives the
data for an (uncalibrated) reliability curve: equal-count bins of the score with the
mean score and observed share terminated in each. `by_group` repeats the point metrics
within each level of a stratifier (phase).

The implementations are numpy-only so the bootstrap stays fast; the tests check each
against scikit-learn and against synthetic cases with known answers.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.stats import rankdata

EPS = 1e-15
CAPTURE_FRACTIONS = (0.10, 0.20)
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 20261201
CI_LEVEL = 0.95


def _arrays(y, p) -> tuple[np.ndarray, np.ndarray]:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("y and p must be 1-d arrays of the same length")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("y must be 0/1")
    if np.isnan(p).any():
        raise ValueError("scores contain NaN")
    return y, p


def auroc(y, p) -> float:
    y, p = _arrays(y, p)
    n_pos, n_neg = y.sum(), len(y) - y.sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(p)  # average ranks: ties count one half
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def auprc(y, p) -> float:
    y, p = _arrays(y, p)
    n_pos = y.sum()
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    ys, ps = y[order], p[order]
    tp, fp = np.cumsum(ys), np.cumsum(1 - ys)
    # Keep the last row of each run of tied scores: thresholds are distinct scores.
    last = np.r_[ps[1:] != ps[:-1], True]
    tp, fp = tp[last], fp[last]
    precision = tp / (tp + fp)
    recall = tp / n_pos
    recall_gain = np.diff(np.r_[0.0, recall])
    return float((recall_gain * precision).sum())


def brier(y, p) -> float:
    y, p = _arrays(y, p)
    return float(np.mean((p - y) ** 2))


def log_loss(y, p) -> float:
    y, p = _arrays(y, p)
    q = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def capture_at(y, p, fraction: float) -> float:
    """Share of all terminations in the top `fraction` of trials by score, ties shared in proportion."""
    y, p = _arrays(y, p)
    n_pos = y.sum()
    if n_pos == 0:
        return float("nan")
    k = fraction * len(y)  # trials taken, possibly fractional
    order = np.argsort(-p, kind="mergesort")
    ys, ps = y[order], p[order]
    cutoff = ps[min(int(np.ceil(k)) - 1, len(ps) - 1)] if k > 0 else np.inf
    above = ps > cutoff
    tied = ps == cutoff
    room = k - above.sum()  # slots left for the tied block
    tied_n = tied.sum()
    tied_share = 0.0 if tied_n == 0 else min(max(room, 0.0), tied_n) / tied_n
    captured = ys[above].sum() + tied_share * ys[tied].sum()
    return float(captured / n_pos)


def point_metrics(y, p) -> dict[str, float]:
    """Every point metric, in report order."""
    out = {"auroc": auroc(y, p), "auprc": auprc(y, p), "brier": brier(y, p), "log_loss": log_loss(y, p)}
    for f in CAPTURE_FRACTIONS:
        out[f"capture_{int(round(f * 100))}"] = capture_at(y, p, f)
    out["n"] = float(len(y))
    out["prevalence"] = float(np.mean(np.asarray(y, dtype=float)))
    out["mean_score"] = float(np.mean(np.asarray(p, dtype=float)))
    return out


METRIC_NAMES = ("auroc", "auprc", "brier", "log_loss", "capture_10", "capture_20")


def _bootstrap_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def _interval(values: np.ndarray) -> tuple[float, float]:
    alpha = (1 - CI_LEVEL) / 2
    values = values[~np.isnan(values)]
    return float(np.quantile(values, alpha)), float(np.quantile(values, 1 - alpha))


def _metric_fns() -> dict[str, Callable]:
    fns: dict[str, Callable] = {"auroc": auroc, "auprc": auprc, "brier": brier, "log_loss": log_loss}
    for f in CAPTURE_FRACTIONS:
        fns[f"capture_{int(round(f * 100))}"] = lambda y, p, f=f: capture_at(y, p, f)
    return fns


def bootstrap_ci(y, p, n_boot: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED) -> dict[str, tuple[float, float]]:
    """Percentile CIs for every metric over trials resampled with replacement."""
    y, p = _arrays(y, p)
    idx = _bootstrap_indices(len(y), n_boot, seed)
    out = {}
    for name, fn in _metric_fns().items():
        vals = np.array([fn(y[i], p[i]) for i in idx])
        out[name] = _interval(vals)
    return out


def paired_bootstrap_gap(y, p_a, p_b, n_boot: int = N_BOOTSTRAP,
                         seed: int = BOOTSTRAP_SEED) -> dict[str, dict[str, float]]:
    """Metric(a) - metric(b) on the same trials, with a CI from one shared resample per draw.

    `y` is shared: a and b score the same trials (checked by the caller on nct_id).
    """
    y, p_a = _arrays(y, p_a)
    _, p_b = _arrays(y, p_b)
    idx = _bootstrap_indices(len(y), n_boot, seed)
    out = {}
    for name, fn in _metric_fns().items():
        gap = fn(y, p_a) - fn(y, p_b)
        draws = np.array([fn(y[i], p_a[i]) - fn(y[i], p_b[i]) for i in idx])
        low, high = _interval(draws)
        out[name] = {"gap": float(gap), "low": low, "high": high}
    return out


def paired_bootstrap_contrast(y, scores: list, weights: list[float], n_boot: int = N_BOOTSTRAP,
                              seed: int = BOOTSTRAP_SEED) -> dict[str, dict[str, float]]:
    """A weighted sum of metrics over several score vectors on the same trials, with a paired CI.

    `sum(w_i * metric(scores_i))`, every term computed on the same resampled trials in each
    draw. With weights (1, -1, -1, 1) over (a1, b1, a2, b2) it is the difference between two
    paired gaps, (m(a1) - m(b1)) - (m(a2) - m(b2)): for example whether the leakage gap is
    the same size under two libraries, or after a feature group is removed.
    """
    if len(scores) != len(weights) or not scores:
        raise ValueError("one weight per score vector")
    y, first = _arrays(y, scores[0])
    arrays = [first] + [_arrays(y, s)[1] for s in scores[1:]]
    idx = _bootstrap_indices(len(y), n_boot, seed)
    out = {}
    for name, fn in _metric_fns().items():
        point = sum(w * fn(y, s) for w, s in zip(weights, arrays))
        draws = np.array([sum(w * fn(y[i], s[i]) for w, s in zip(weights, arrays)) for i in idx])
        low, high = _interval(draws)
        out[name] = {"gap": float(point), "low": low, "high": high}
    return out


def reliability(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Equal-count score bins: mean score, observed share terminated, and count per bin."""
    y, p = _arrays(y, p)
    order = np.argsort(p, kind="mergesort")
    bins = np.array_split(order, n_bins)
    rows = [{"bin": i + 1, "n": len(b), "mean_score": float(p[b].mean()), "observed": float(y[b].mean())}
            for i, b in enumerate(bins) if len(b)]
    return pd.DataFrame(rows)


def by_group(y, p, groups) -> pd.DataFrame:
    """Point metrics within each level of `groups` (for example phase)."""
    y, p = _arrays(y, p)
    groups = pd.Series(np.asarray(groups, dtype=object))
    rows = []
    for g in sorted(groups.dropna().unique()):
        m = (groups == g).to_numpy()
        rows.append({"group": g, **point_metrics(y[m], p[m])})
    return pd.DataFrame(rows)
