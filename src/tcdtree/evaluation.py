"""Resampling tools of the evaluation protocol.

On a temporal hold-out, intervals come from bootstrap resamples of the test
objects, clustered when objects belong to groups (for example students with
several registrations); they describe the variability of the fitted policies
on new objects.  Differences between policies are paired: the same resamples
are used for all policies.  They are not tests of equivalence or
non-inferiority, for which a margin would have to be fixed in advance.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

__all__ = ["bootstrap_weights", "bootstrap_metrics", "percentile_interval", "paired_differences",
           "operating_curve"]


def bootstrap_weights(n: int, n_boot: int = 1000, seed: int = 0, groups=None) -> np.ndarray:
    """Multiplicities of ``n`` objects in ``n_boot`` bootstrap resamples.

    With ``groups`` (a cluster label per object) whole clusters are resampled.
    Returns an integer array of shape ``(n_boot, n)``.
    """
    rng = np.random.default_rng(seed)
    if groups is None:
        idx = rng.integers(0, n, size=(n_boot, n))
        W = np.zeros((n_boot, n), dtype=np.int32)
        for b in range(n_boot):
            W[b] = np.bincount(idx[b], minlength=n)
        return W
    codes, uniq = pd.factorize(pd.Series(groups).to_numpy())
    G = len(uniq)
    W = np.zeros((n_boot, n), dtype=np.int32)
    for b in range(n_boot):
        cnt = np.bincount(rng.integers(0, G, size=G), minlength=G)
        W[b] = cnt[codes]
    return W


def bootstrap_metrics(y, pred, stage, last, W: np.ndarray) -> Dict[str, np.ndarray]:
    """Accuracy, sensitivity, specificity, precision, timely and ahead sensitivity
    and the alarm workload on every resample (rows of ``W``)."""
    y = np.asarray(y).astype(bool)
    pr = np.asarray(pred).astype(bool)
    lead = np.asarray(last) - np.asarray(stage)
    cnt = lambda a: (W * a[None, :]).sum(axis=1).astype(float)  # noqa: E731
    tp, fp, fn, tn = cnt(y & pr), cnt(~y & pr), cnt(y & ~pr), cnt(~y & ~pr)
    tim, ahd = cnt(y & pr & (lead >= 0)), cnt(y & pr & (lead >= 1))
    n = W.sum(axis=1).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        sens, spec = tp / (tp + fn), tn / (tn + fp)
        return {"accuracy": (tp + tn) / n, "sensitivity": sens, "specificity": spec,
                "precision": tp / (tp + fp), "balanced_accuracy": (sens + spec) / 2,
                "timely_sensitivity": tim / (tp + fn), "ahead_sensitivity": ahd / (tp + fn),
                "alarms": (tp + fp) / n}


def percentile_interval(a, level: float = 0.95):
    """Percentile interval of the finite values of ``a``."""
    a = np.asarray(a, float)
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return float("nan"), float("nan")
    lo = (1 - level) / 2 * 100
    return tuple(np.percentile(a, [lo, 100 - lo]))


def paired_differences(y, last, preds: Dict[str, pd.DataFrame], ref: str = "tcdt",
                       comparators: Optional[Sequence[str]] = None, n_boot: int = 1000, seed: int = 0,
                       groups=None, metrics=("accuracy", "timely_sensitivity")) -> pd.DataFrame:
    """Paired bootstrap differences ``ref - comparator`` on the same resamples.

    ``preds`` maps a policy to a DataFrame with ``pred`` and ``stage`` indexed like
    ``y``.  Returns one row per comparator and metric with the point difference
    and its percentile interval.
    """
    y = pd.Series(y)
    W = bootstrap_weights(len(y), n_boot, seed, groups)
    last = pd.Series(last).loc[y.index].to_numpy()
    arr = {m: bootstrap_metrics(y.to_numpy(), p["pred"].loc[y.index], p["stage"].loc[y.index], last, W)
           for m, p in preds.items()}
    point = {m: bootstrap_metrics(y.to_numpy(), p["pred"].loc[y.index], p["stage"].loc[y.index], last,
                                  np.ones((1, len(y)), dtype=np.int32)) for m, p in preds.items()}
    comparators = comparators or [m for m in preds if m != ref]
    rows = []
    for c in comparators:
        for met in metrics:
            d = arr[ref][met] - arr[c][met]
            lo, hi = percentile_interval(d)
            rows.append({"comparator": c, "metric": met, "difference": float(point[ref][met][0] - point[c][met][0]),
                         "low": lo, "high": hi})
    return pd.DataFrame(rows)


def operating_curve(fit_predict, taus: Sequence[float], y, last) -> pd.DataFrame:
    """Alarm workload and timely sensitivity of one policy over thresholds.

    ``fit_predict(tau)`` returns a DataFrame with ``pred`` and ``stage`` for the
    test objects (refitting where the policy depends on ``tau``).  Placing the
    threshold with test labels is descriptive only.
    """
    rows = []
    y = pd.Series(y)
    for tau in taus:
        p = fit_predict(tau)
        m = bootstrap_metrics(y.to_numpy(), p["pred"].loc[y.index], p["stage"].loc[y.index],
                              pd.Series(last).loc[y.index].to_numpy(), np.ones((1, len(y)), dtype=np.int32))
        rows.append({"tau": tau, **{k: float(v[0]) for k, v in m.items()}})
    return pd.DataFrame(rows)
