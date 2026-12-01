"""Conditional-inference growth of one stage of a tree.

Split selection follows the conditional-inference framework of Hothorn, Hornik
and Zeileis (2006): at a node every admissible variable is tested for
association with the target, the p-values are adjusted for the number of
variables tested, and the node is split only if the smallest adjusted p-value
is below ``alpha``.  The cut point of the selected variable maximises the same
statistic for the induced two-group comparison.

For a numeric (binary, ordinal or continuous) covariate and a numeric target
the statistic with identity score functions is ``T = (n - 1) r^2``, ``r`` being
the Pearson correlation in the node; under independence it is asymptotically
chi-square with one degree of freedom, as in ``partykit::ctree``.  In hazard
mode the target is replaced by log-rank scores of the right-censored times
inside the period, which is how conditional inference treats a censored
response.

On 40 simulated data sets with binary and continuous variables this
implementation selected the same split variables, with the same node and child
sizes and event counts, as ``partykit::ctree`` (version 1.2-29) in all 73
splits; the comparison is part of the test suite.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import chi2

__all__ = [
    "FLAG", "DEFER", "CLEAR", "Node", "Params", "association_tests", "best_cut", "logrank_scores",
    "km_interval_hazard", "grow", "route", "leaves", "assign",
]

#: Action of a cell that raises the alarm at its decision time (final).
FLAG = "flag"
#: Action of a cell that postpones the decision to the next decision time.
DEFER = "defer"
#: Action of a cell of the last stage that ends without an alarm (final).
CLEAR = "clear"


# ----------------------------------------------------------------------------
# Split statistics
# ----------------------------------------------------------------------------
def association_tests(X: np.ndarray, y: np.ndarray):
    """Linear association test of every column of ``X`` with ``y``.

    Parameters
    ----------
    X : ndarray of shape (n, p)
        Candidate split variables; missing values (NaN) are ignored column-wise.
    y : ndarray of shape (n,)
        Target (0/1 events or log-rank scores).

    Returns
    -------
    stat, p_value, n_used : ndarray of shape (p,)
        ``stat = (n - 1) r^2`` with its asymptotic chi-square(1) p-value and the
        number of complete pairs; untestable columns (fewer than three pairs or
        no variation) get NaN.
    """
    ok = ~np.isnan(X)
    n = ok.sum(axis=0).astype(float)
    Xz = np.where(ok, X, 0.0)
    yy = y[:, None] * ok
    sx, sy = Xz.sum(0), yy.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mx, my = sx / n, sy / n
        sxx = (Xz ** 2).sum(0) - n * mx ** 2
        syy = (yy ** 2).sum(0) - n * my ** 2
        sxy = (Xz * yy).sum(0) - n * mx * my
        r2 = sxy ** 2 / (sxx * syy)
        stat = (n - 1.0) * r2
    bad = (n < 3) | (sxx <= 1e-12) | (syy <= 1e-12)
    stat = np.where(bad, np.nan, stat)
    return stat, chi2.sf(stat, 1), n


def best_cut(x: np.ndarray, y: np.ndarray, minbucket: int):
    """Cut point maximising the two-sample statistic of ``1[x <= c]`` versus ``y``.

    Both children must hold at least ``minbucket`` observations.  Returns
    ``(cut, statistic)`` or ``None`` when no admissible cut exists.
    """
    ok = ~np.isnan(x)
    xs, ys = x[ok], y[ok]
    n = len(xs)
    order = np.argsort(xs, kind="mergesort")
    xs, ys = xs[order], ys[order]
    cuts = np.nonzero(np.diff(xs) > 0)[0]            # last index of the left child
    cuts = cuts[(cuts + 1 >= minbucket) & (n - cuts - 1 >= minbucket)]
    if len(cuts) == 0:
        return None
    nl = cuts + 1.0
    sl = np.cumsum(ys)[cuts]
    st, syy = ys.sum(), ((ys - ys.mean()) ** 2).sum()
    if syy <= 1e-12:
        return None
    sxy = sl - nl * st / n                           # covariance terms for 1[x <= c]
    sxx = nl - nl ** 2 / n
    stat = (n - 1.0) * sxy ** 2 / (sxx * syy)
    j = int(np.argmax(stat))
    return 0.5 * (xs[cuts[j]] + xs[cuts[j] + 1]), float(stat[j])


def logrank_scores(time: np.ndarray, event: np.ndarray) -> np.ndarray:
    """Log-rank scores of right-censored times inside one period.

    The score of an object is its event indicator minus the Nelson-Aalen
    cumulative hazard at its own time (a martingale residual).  These are the
    scores that ``partykit::ctree`` uses for a censored response.  When nobody
    is censored and all times are equal, they are the binary target shifted by a
    constant, so the split statistics equal those of the binary target.
    """
    time, event = np.asarray(time, float), np.asarray(event, bool)
    u = np.unique(time[event])
    if len(u) == 0:
        return event.astype(float)
    n_at = np.array([(time >= v).sum() for v in u], float)
    d_at = np.array([((time == v) & event).sum() for v in u], float)
    cum = np.cumsum(d_at / n_at)
    j = np.searchsorted(u, time, side="right") - 1
    return event.astype(float) - np.where(j >= 0, cum[np.clip(j, 0, None)], 0.0)


def km_interval_hazard(time: np.ndarray, event: np.ndarray) -> float:
    """Kaplan-Meier hazard of one period, ``1 - S_KM(end of period)``.

    ``time`` is measured from the start of the period for the objects at risk at
    its start; objects present at its end carry the period length.
    """
    time, event = np.asarray(time, float), np.asarray(event, bool)
    s = 1.0
    for v in np.unique(time[event]):
        s *= 1.0 - ((time == v) & event).sum() / (time >= v).sum()
    return 1.0 - s


# ----------------------------------------------------------------------------
# Nodes and parameters
# ----------------------------------------------------------------------------
@dataclass
class Node:
    """A node of a (staged) tree.

    Split nodes test ``feature <= threshold`` (missing values follow
    ``nan_left``).  Leaves of a staged tree are *cells* with an action; a DEFER
    cell holds the root of the subtree of the next decision time in ``cont``.
    """

    id: int
    stage: int                       #: decision time index k (1-based; 0 for an unstaged tree)
    depth: int                       #: depth inside the stage
    n: int                           #: training objects in the node
    n_pos: int                       #: of which with target 1 (events)
    kind: str = "leaf"               #: "split" or "leaf"
    feature: Optional[str] = None
    threshold: Optional[float] = None
    p_adj: Optional[float] = None
    stat: Optional[float] = None
    nan_left: bool = True            #: where missing values go (the larger child)
    left: Optional[Node] = None    #: branch ``x <= threshold``
    right: Optional[Node] = None   #: branch ``x > threshold``
    action: Optional[str] = None     #: cell: FLAG, DEFER or CLEAR
    cont: Optional[Node] = None    #: DEFER cell: root of the next-stage subtree
    n_next: int = 0                  #: DEFER cell: members still at risk at the next decision time
    h: Optional[float] = None        #: hazard mode with event times: Kaplan-Meier hazard of the period
    n_cens: int = 0                  #: hazard mode with event times: censored inside the period

    @property
    def risk(self) -> float:
        """Estimated risk of the node: the Kaplan-Meier period hazard in hazard
        mode with event times, otherwise the share of training events."""
        if self.h is not None:
            return self.h
        return self.n_pos / self.n if self.n else float("nan")

    @property
    def is_leaf(self) -> bool:
        return self.kind == "leaf"


@dataclass
class Params:
    """Parameters of the conditional-inference growth and of the warning rule.

    The defaults are those of the paper: the defaults of ``partykit::ctree``
    (``alpha = 0.05``, ``minsplit = 20``, ``minbucket = 7``), two split levels
    per stage and ``tau = 0.5``.
    """

    alpha: float = 0.05              #: significance level of the split test
    minsplit: int = 20               #: smallest node that may be split
    minbucket: int = 7               #: smallest child
    maxdepth: Optional[int] = 2      #: split levels allowed inside one stage (None: unlimited)
    tau: float = 0.5                 #: a cell raises the alarm when its risk is at least tau
    bonferroni: bool = True          #: adjust the p-values for the number of variables tested

    def replace(self, **changes) -> Params:
        """Copy with some fields changed."""
        return replace(self, **changes)

    @classmethod
    def from_any(cls, params=None, **overrides) -> Params:
        """Build from ``None``, a :class:`Params`, a mapping, plus keyword overrides."""
        if params is None:
            base = cls()
        elif isinstance(params, cls):
            base = params
        elif isinstance(params, dict):
            base = cls(**params)
        else:
            raise TypeError(f"params must be Params, dict or None, not {type(params).__name__}")
        names = {f.name for f in fields(cls)}
        bad = set(overrides) - names
        if bad:
            raise TypeError(f"unknown parameter(s): {', '.join(sorted(bad))}")
        return replace(base, **overrides) if overrides else base


class _Counter:
    def __init__(self):
        self.i = 0

    def next(self):
        self.i += 1
        return self.i


# ----------------------------------------------------------------------------
# Growth of one stage and routing
# ----------------------------------------------------------------------------
def grow(X: pd.DataFrame, y: np.ndarray, stage: int, par: Params, counter: _Counter,
         depth: int = 0, time: Optional[np.ndarray] = None) -> Node:
    """Grow the within-stage part of a tree on the rows of ``X`` (recursive).

    Parameters
    ----------
    X : DataFrame
        Candidate split variables of the members of the node.
    y : ndarray
        Target of the members (event indicator).
    stage : int
        Decision time index recorded in the nodes.
    par : Params
        Growth parameters.
    counter : _Counter
        Supplies node ids.
    depth : int
        Depth of the node inside the stage.
    time : ndarray, optional
        Hazard mode only: time of the event or of censoring inside the period,
        measured from its start; objects still present at its end carry the
        period length.  The split tests then use log-rank scores computed in the
        node and the node risk is the Kaplan-Meier hazard of the period.
    """
    node = Node(counter.next(), stage, depth, len(y), int(y.sum()))
    if time is not None:
        node.h = km_interval_hazard(time, y == 1)
        target = logrank_scores(time, y == 1)
        pure = node.n_pos == 0 or (node.n_pos == len(y))
    else:
        target = y.astype(float)
        pure = node.n_pos in (0, len(y))
    if (len(y) < par.minsplit or pure
            or (par.maxdepth is not None and depth >= par.maxdepth) or X.shape[1] == 0):
        return node
    A = X.to_numpy(float)
    stat, p, _ = association_tests(A, target)
    m = int(np.sum(~np.isnan(stat)))
    if m == 0:
        return node
    p_adj = 1.0 - (1.0 - p) ** m if par.bonferroni else p
    # candidates in order of evidence; equal degrees of freedom, so order by the statistic
    for j in np.argsort(-np.nan_to_num(stat, nan=-1.0)):
        if np.isnan(stat[j]) or not (p_adj[j] < par.alpha):
            break
        cut = best_cut(A[:, j], target, par.minbucket)
        if cut is None:
            continue
        thr, _ = cut
        x = A[:, j]
        left = x <= thr
        miss = np.isnan(x)
        nan_left = left.sum() >= (~left & ~miss).sum()
        left = left | (miss & nan_left)
        node.kind, node.feature, node.threshold = "split", X.columns[j], thr
        node.p_adj, node.stat, node.nan_left = float(p_adj[j]), float(stat[j]), bool(nan_left)
        tl = None if time is None else time[left]
        tr_ = None if time is None else time[~left]
        node.left = grow(X[left], y[left], stage, par, counter, depth + 1, tl)
        node.right = grow(X[~left], y[~left], stage, par, counter, depth + 1, tr_)
        return node
    return node


def route(node: Node, x: pd.Series) -> Node:
    """Send one object down the within-stage part of a tree; returns its leaf."""
    while node.kind == "split":
        v = x[node.feature]
        go_left = node.nan_left if pd.isna(v) else v <= node.threshold
        node = node.left if go_left else node.right
    return node


def leaves(node: Node) -> List[Node]:
    """Leaves of the within-stage part of a tree (subtrees in ``cont`` excluded)."""
    if node.kind == "leaf":
        return [node]
    return leaves(node.left) + leaves(node.right)


def assign(node: Node, X: pd.DataFrame) -> Dict[int, np.ndarray]:
    """Row positions of ``X`` falling into each within-stage leaf (vectorised routing)."""
    out: Dict[int, np.ndarray] = {}

    def rec(nd, idx):
        if nd.kind == "leaf":
            out[nd.id] = idx
            return
        v = X[nd.feature].to_numpy(float)[idx]
        left = np.where(np.isnan(v), nd.nan_left, v <= nd.threshold)
        rec(nd.left, idx[left])
        rec(nd.right, idx[~left])

    rec(node, np.arange(len(X)))
    return out
