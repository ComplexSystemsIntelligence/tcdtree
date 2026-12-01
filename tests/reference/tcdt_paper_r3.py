
"""tcdt.py -- Temporally consistent decision trees (TCDT).

A staged decision tree for processes observed at decision times t_1 < ... < t_K
on a shrinking risk set.  Every root-to-leaf path uses split variables in
non-decreasing order of observation time, later stages are fitted only on
objects that are (i) still deferred by the earlier stages and (ii) still at
risk, and every leaf carries an action: FLAG (alarm raised at that decision
time, final), DEFER (wait for the next decision time) or CLEAR (final stage,
no alarm).

Split selection follows the conditional-inference idea of Hothorn, Hornik and
Zeileis (2006): at each node every admissible variable is tested for
association with the target, the p-values are multiplicity-adjusted, and the
node is split only if the smallest adjusted p-value is below alpha.

Only numpy, pandas and scipy are required.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence
import numpy as np
import pandas as pd
from scipy.stats import chi2

FLAG, DEFER, CLEAR = "flag", "defer", "clear"


# ----------------------------------------------------------------------------
# 1. Conditional-inference split selection for one node
# ----------------------------------------------------------------------------
def association_tests(X: np.ndarray, y: np.ndarray):
    """Linear association test of every column of X with y.

    For a numeric (binary, ordinal or continuous) covariate x and target y the
    conditional-inference statistic with identity score functions equals
    c = (n - 1) * r^2, r being the Pearson correlation, and is asymptotically
    chi-square with one degree of freedom under independence.
    Missing values (NaN) are ignored column-wise.
    Returns (statistic, p_value, n_used); untestable columns get NaN.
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
    """Cut point c maximising the two-sample statistic of 1[x <= c] versus y,
    subject to both children holding at least `minbucket` observations."""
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
    """Log-rank scores (martingale residuals) of right-censored times inside one
    interval: event indicator minus the Nelson-Aalen cumulative hazard at the
    object's own time.  These are the scores that partykit::ctree uses for a
    censored response; when nobody is censored and all times are equal, they
    are the binary target shifted by a constant, so the split statistics equal
    those of the binary target."""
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
    """1 - Kaplan-Meier survival to the end of the interval, from the times of
    the objects at risk at its start (times measured from the start)."""
    time, event = np.asarray(time, float), np.asarray(event, bool)
    s = 1.0
    for v in np.unique(time[event]):
        s *= 1.0 - ((time == v) & event).sum() / (time >= v).sum()
    return 1.0 - s


@dataclass
class Node:
    id: int
    stage: int                       # decision time index k (1-based)
    depth: int                       # depth inside the stage
    n: int                           # training objects in the node
    n_pos: int                       # of which target = 1
    kind: str = "leaf"               # "split" or "leaf"
    feature: Optional[str] = None
    threshold: Optional[float] = None
    p_adj: Optional[float] = None
    stat: Optional[float] = None
    nan_left: bool = True            # where missing values go (larger child)
    left: Optional["Node"] = None    # x <= threshold
    right: Optional["Node"] = None   # x >  threshold
    action: Optional[str] = None     # leaf: FLAG / DEFER / CLEAR
    cont: Optional["Node"] = None    # DEFER leaf: root of the next-stage subtree
    n_next: int = 0                  # DEFER leaf: members still at risk at the next time
    h: Optional[float] = None        # hazard mode with event times: Kaplan-Meier hazard of the interval
    n_cens: int = 0                  # hazard mode with event times: censored inside the interval

    @property
    def risk(self) -> float:
        if self.h is not None:
            return self.h
        return self.n_pos / self.n if self.n else float("nan")


@dataclass
class Params:
    alpha: float = 0.05              # significance level of the split test
    minsplit: int = 20               # smallest node that may be split
    minbucket: int = 7               # smallest child
    maxdepth: Optional[int] = 2      # depth allowed inside one stage (None: unlimited)
    tau: float = 0.5                 # FLAG when the leaf risk is at least tau
    bonferroni: bool = True


class _Counter:
    def __init__(self): self.i = 0
    def next(self):
        self.i += 1
        return self.i


def grow(X: pd.DataFrame, y: np.ndarray, stage: int, par: Params, counter: _Counter,
         depth: int = 0, time: Optional[np.ndarray] = None) -> Node:
    """Grow the within-stage part of the tree on the rows of X (recursive).

    time (hazard mode only): time of the event or of censoring inside the
    interval, measured from its start; objects that are still present at its
    end carry the interval length.  With `time`, y is the event indicator, the
    split tests use log-rank scores computed in the node, and the leaf hazard
    is the Kaplan-Meier hazard of the interval.  Without `time` every object is
    assumed to be observed to the end of the interval (or to its event)."""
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
    # candidates in order of evidence; equal df, so order by the statistic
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
    """Send one object down the within-stage part of the tree; returns its leaf."""
    while node.kind == "split":
        v = x[node.feature]
        go_left = node.nan_left if pd.isna(v) else v <= node.threshold
        node = node.left if go_left else node.right
    return node


def leaves(node: Node) -> List[Node]:
    if node.kind == "leaf":
        return [node]
    return leaves(node.left) + leaves(node.right)


def assign(node: Node, X: pd.DataFrame) -> Dict[int, np.ndarray]:
    """Row positions of X falling into each within-stage leaf (vectorised routing)."""
    out: Dict[int, np.ndarray] = {}
    def rec(nd, idx):
        if nd.kind == "leaf":
            out[nd.id] = idx
            return
        v = X[nd.feature].to_numpy(float)[idx]
        left = np.where(np.isnan(v), nd.nan_left, v <= nd.threshold)
        rec(nd.left, idx[left]); rec(nd.right, idx[~left])
    rec(node, np.arange(len(X)))
    return out


# ----------------------------------------------------------------------------
# 2. The staged, temporally consistent tree
# ----------------------------------------------------------------------------
class TCDT:
    """Temporally consistent decision tree.

    Parameters
    ----------
    params : Params
    mode   : "warning" -- one target per object (event within the horizon);
                          FLAG leaves are final, DEFER leaves are refined at the
                          next decision time on the objects still at risk.
             "hazard"  -- one target per object and stage (event in the period
                          that follows t_k); no leaf is final, so the stages
                          form a nested partition of the successive risk sets
                          and the leaf frequencies are discrete-time hazards.
    """

    def __init__(self, params: Params = None, mode: str = "warning"):
        self.par = params or Params()
        assert mode in ("warning", "hazard")
        self.mode = mode

    # -- fitting ------------------------------------------------------------
    def fit(self, X: Sequence[pd.DataFrame], y, time: Optional[Sequence[pd.Series]] = None,
            interval_length: Optional[Sequence[float]] = None):
        """X[k-1]: features known at t_k, one row per object at risk at t_k
        (index = object id).  y: Series (warning mode) or list of Series, one
        per stage and indexed like X[k-1] (hazard mode).

        Hazard mode with censoring inside the intervals: `time[k-1]` gives, for
        every object at risk at t_k, the time from t_k to its event or to its
        censoring, or the interval length t_{k+1} - t_k if it is still present
        at t_{k+1} (`interval_length[k-1]`).  An object censored inside
        interval k belongs to X[k-1] but not to X[k].  Without `time`, every
        object at risk at t_k is taken to be observed to t_{k+1} or to its event."""
        self.K = len(X)
        self.features_ = [list(x.columns) for x in X]
        self._counter = _Counter()
        self._y = y
        if time is not None:
            assert self.mode == "hazard", "event times are used in hazard mode only"
            assert interval_length is not None and len(interval_length) == self.K
        self._time, self._delta = time, interval_length
        self.root = self._fit_stage(X, 1, X[0].index)
        return self

    def _target(self, k: int, ids) -> np.ndarray:
        y = self._y if self.mode == "warning" else self._y[k - 1]
        return y.loc[ids].to_numpy(int)

    def _times(self, k: int, ids):
        return None if self._time is None else self._time[k - 1].loc[ids].to_numpy(float)

    def _fit_stage(self, X, k: int, ids) -> Node:
        Xk = X[k - 1].loc[ids]
        yk, tk = self._target(k, ids), self._times(k, ids)
        root = grow(Xk, yk, k, self.par, self._counter, time=tk)
        members = assign(root, Xk)
        for leaf in leaves(root):
            if tk is not None:
                pos = members[leaf.id]
                leaf.n_cens = int(((yk[pos] == 0) & (tk[pos] < self._delta[k - 1])).sum())
            last = k == self.K
            if self.mode == "warning" and leaf.risk >= self.par.tau:
                leaf.action = FLAG
            elif last:
                leaf.action = CLEAR
            else:
                leaf.action = DEFER
                nxt = Xk.index[members[leaf.id]].intersection(X[k].index)
                leaf.n_next = len(nxt)
                if len(nxt) > 0:
                    leaf.cont = self._fit_stage(X, k + 1, nxt)
        return root

    # -- prediction ---------------------------------------------------------
    def predict(self, X: Sequence[pd.DataFrame]) -> pd.DataFrame:
        """Online prediction.  Every object enters at t_1 and moves on while it
        is deferred and still present in the next risk set.  Columns:
        pred (1 = flagged), stage (decision time of the last leaf reached),
        action, leaf, risk (training frequency of that leaf)."""
        ids = X[0].index
        out = pd.DataFrame({"pred": 0, "stage": 0, "action": "", "leaf": 0, "risk": np.nan}, index=ids)

        def descend(root: Node, k: int, members: pd.Index):
            Xk = X[k - 1].loc[members]
            lv = {l.id: l for l in leaves(root)}
            for lid, pos in assign(root, Xk).items():
                leaf, here = lv[lid], members[pos]
                if len(here) == 0:
                    continue
                go_on = pd.Index([])
                if leaf.action == DEFER and leaf.cont is not None and k < len(X):
                    go_on = here.intersection(X[k].index)
                stay = here.difference(go_on)
                if len(stay):
                    out.loc[stay, ["pred", "stage", "action", "leaf", "risk"]] = \
                        [int(leaf.action == FLAG), k, leaf.action, leaf.id, leaf.risk]
                if len(go_on):
                    descend(leaf.cont, k + 1, go_on)

        descend(self.root, 1, ids)
        return out

    def predict_slow(self, X: Sequence[pd.DataFrame]) -> pd.DataFrame:
        """Object-by-object version of `predict`, kept as a readable reference."""
        ids = X[0].index
        rec = {c: [] for c in ("pred", "stage", "action", "leaf", "risk")}
        present = [set(x.index) for x in X]
        for i in ids:
            node, k = self.root, 1
            while True:
                leaf = route(node, X[k - 1].loc[i])
                if leaf.action == DEFER and leaf.cont is not None and k < len(X) and i in present[k]:
                    node, k = leaf.cont, k + 1
                    continue
                break
            rec["pred"].append(int(leaf.action == FLAG)); rec["stage"].append(k)
            rec["action"].append(leaf.action); rec["leaf"].append(leaf.id); rec["risk"].append(leaf.risk)
        return pd.DataFrame(rec, index=ids)

    def hazards(self, X: Sequence[pd.DataFrame]) -> pd.DataFrame:
        """Hazard mode: leaf hazard of every object at every stage it is at risk
        (NaN afterwards).  Columns h1..hK."""
        assert self.mode == "hazard"
        ids = X[0].index
        H = pd.DataFrame(np.nan, index=ids, columns=[f"h{k}" for k in range(1, self.K + 1)])
        present = [set(x.index) for x in X]
        fallback = self.stage_hazards()
        self.n_fallback_ = 0
        for i in ids:
            node, k = self.root, 1
            while i in present[k - 1]:
                if node is None:                       # cell without subtree: no training object reached t_k
                    H.at[i, f"h{k}"] = fallback[k - 1]; self.n_fallback_ += 1
                else:
                    leaf = route(node, X[k - 1].loc[i])
                    H.at[i, f"h{k}"] = leaf.risk
                    node = leaf.cont
                k += 1
                if k > self.K:
                    break
        return H

    def stage_hazards(self) -> List[float]:
        """Hazard of every period over the whole training risk set, pooled over
        the cells of the stage (used for objects in a cell without subtree)."""
        out = []
        for k in range(1, self.K + 1):
            cells = [n for n in self.nodes() if n.kind == "leaf" and n.stage == k]
            n = sum(c.n for c in cells)
            out.append(sum(c.risk * c.n for c in cells) / n if n else float("nan"))
        return out

    # -- description --------------------------------------------------------
    def nodes(self) -> List[Node]:
        out = []
        def rec(nd):
            if nd is None:
                return
            out.append(nd)
            if nd.kind == "split":
                rec(nd.left); rec(nd.right)
            else:
                rec(nd.cont)
        rec(self.root)
        return out

    def summary(self) -> Dict[str, float]:
        nd = self.nodes()
        final = [n for n in nd if n.kind == "leaf" and n.action in (FLAG, CLEAR)]
        return {"splits": sum(n.kind == "split" for n in nd),
                "decision_leaves": len(final),
                "flag_leaves": sum(n.action == FLAG for n in final),
                "tci": tci(self.root, lambda n: n.stage),
                "relevant_splits": relevant_splits(self.root, self.par.tau)}

    def to_text(self, names: Dict[str, str] = None, fmt=None) -> str:
        """Indented rule listing of the whole staged tree."""
        names = names or {}
        fmt = fmt or (lambda f, thr, left: f"{names.get(f, f)} {'<=' if left else '>'} {thr:g}")
        lines = []
        def rec(nd, ind):
            pad = "  " * ind
            if nd.kind == "split":
                lines.append(f"{pad}[t{nd.stage}] {fmt(nd.feature, nd.threshold, True)}   (n={nd.n}, p={nd.p_adj:.2g})")
                rec(nd.left, ind + 1)
                lines.append(f"{pad}[t{nd.stage}] {fmt(nd.feature, nd.threshold, False)}")
                rec(nd.right, ind + 1)
            else:
                tag = {FLAG: "FLAG", DEFER: "defer", CLEAR: "clear"}[nd.action]
                extra = f", at risk at t{nd.stage + 1}: {nd.n_next}" if nd.action == DEFER else ""
                lines.append(f"{pad}-> {tag} at t{nd.stage}: n={nd.n}, risk={nd.risk:.3f}{extra}")
                if nd.cont is not None:
                    rec(nd.cont, ind + 1)
        rec(self.root, 0)
        return "\n".join(lines)


# ----------------------------------------------------------------------------
# 3. Temporal consistency index for any tree built from Node objects
# ----------------------------------------------------------------------------
def tci(root: Node, time_of) -> float:
    """Share of split nodes whose observation time is not earlier than that of
    the closest split above them.  `time_of(node)` returns the time index of a
    split node.  The root split counts as consistent; a tree without splits
    has TCI = 1."""
    good = total = 0
    def rec(nd, t_parent):
        nonlocal good, total
        if nd is None:
            return
        if nd.kind == "split":
            t = time_of(nd)
            total += 1
            good += int(t_parent is None or t >= t_parent)
            rec(nd.left, t); rec(nd.right, t)
        else:
            rec(nd.cont, t_parent)
    rec(root, None)
    return good / total if total else 1.0


def decision_signature(node: Optional[Node], tau: float = 0.5):
    """Nested description of the decisions below a node.  Two subtrees with the
    same signature lead to the same actions at the same decision times."""
    if node is None:
        return "none"
    if node.kind == "split":
        a, b = decision_signature(node.left, tau), decision_signature(node.right, tau)
        return a if a == b else (node.feature, node.threshold, a, b)
    action = node.action or (FLAG if node.risk >= tau else CLEAR)
    return (action, decision_signature(node.cont, tau)) if action == DEFER else action


def relevant_splits(node: Optional[Node], tau: float = 0.5) -> int:
    """Number of splits whose two branches differ in an action or in the later
    rule.  The other splits only refine the risk estimate of a cell."""
    if node is None:
        return 0
    if node.kind == "split":
        differ = decision_signature(node.left, tau) != decision_signature(node.right, tau)
        return int(differ) + relevant_splits(node.left, tau) + relevant_splits(node.right, tau)
    return relevant_splits(node.cont, tau)


def questions_to_leaf(root: Node) -> Dict[int, int]:
    """Leaf id -> number of split tests on the way from the root of the (staged)
    tree to that leaf."""
    out = {}
    def rec(nd, above):
        if nd.kind == "split":
            rec(nd.left, above + 1); rec(nd.right, above + 1)
        else:
            out[nd.id] = above
            if nd.cont is not None:
                rec(nd.cont, above)
    rec(root, 0)
    return out


# ----------------------------------------------------------------------------
# 4. Reference models built from the same split rule
# ----------------------------------------------------------------------------
class SingleTree:
    """One conditional-inference tree on a single feature table (no staging)."""
    def __init__(self, params: Params = None, maxdepth: Optional[int] = None):
        self.par = Params(**{**(params or Params()).__dict__, "maxdepth": maxdepth})
    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.root = grow(X, y.loc[X.index].to_numpy(int), 0, self.par, _Counter())
        return self
    def predict_risk(self, X: pd.DataFrame) -> pd.Series:
        risk = np.empty(len(X))
        lv = {l.id: l for l in leaves(self.root)}
        for lid, idx in assign(self.root, X).items():
            risk[idx] = lv[lid].risk
        return pd.Series(risk, index=X.index)
    def n_splits(self) -> int:
        def rec(nd): return 0 if nd.kind == "leaf" else 1 + rec(nd.left) + rec(nd.right)
        return rec(self.root)
    def questions(self, X: pd.DataFrame) -> pd.Series:
        """Number of split tests applied to every row of X."""
        q, depth = np.zeros(len(X)), questions_to_leaf(self.root)
        for lid, idx in assign(self.root, X).items():
            q[idx] = depth[lid]
        return pd.Series(q, index=X.index)


def cascade_predict(risk_by_stage: Sequence[pd.Series], tau: float = 0.5) -> pd.DataFrame:
    """Turn stage-wise risk scores (each defined on its own risk set) into an
    early-warning policy: an object is flagged at the first decision time at
    which its risk reaches tau."""
    ids = risk_by_stage[0].index
    pred = pd.Series(0, index=ids); stage = pd.Series(0, index=ids)
    for k, r in enumerate(risk_by_stage, start=1):
        r = r.reindex(ids)
        at_risk = r.notna() & (pred == 0)
        stage[at_risk] = k
        pred[at_risk & (r >= tau)] = 1
    return pd.DataFrame({"pred": pred, "stage": stage})


# ----------------------------------------------------------------------------
# 5. Evaluation
# ----------------------------------------------------------------------------
def classification_metrics(y: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    div = lambda a, b: a / b if b else float("nan")
    sens, spec, prec = div(tp, tp + fn), div(tn, tn + fp), div(tp, tp + fp)
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return {"accuracy": div(tp + tn, len(y)), "sensitivity": sens, "specificity": spec,
            "precision": prec, "f1": div(2 * tp, 2 * tp + fp + fn),
            "balanced_accuracy": (sens + spec) / 2, "mcc": div(tp * tn - fp * fn, den),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def timeliness_metrics(y, pred, flag_stage, last_stage) -> Dict[str, float]:
    """Timing of the alarms among true events.
    last_stage[i]: last decision time at which object i was still at risk.
    An alarm is `timely` when it is raised no later than that time
    (lead = last_stage - flag_stage >= 0) and `ahead` when lead >= 1."""
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    lead = np.asarray(last_stage) - np.asarray(flag_stage)
    ev, hit = y == 1, (y == 1) & (pred == 1)
    div = lambda a, b: a / b if b else float("nan")
    return {"timely_sensitivity": div(int((hit & (lead >= 0)).sum()), int(ev.sum())),
            "ahead_sensitivity": div(int((hit & (lead >= 1)).sum()), int(ev.sum())),
            "mean_flag_stage": float(np.asarray(flag_stage)[hit].mean()) if hit.any() else float("nan"),
            "mean_lead": float(lead[hit].mean()) if hit.any() else float("nan")}


# ----------------------------------------------------------------------------
# 6. Retrospective feature table (what an unconstrained tree would be given)
# ----------------------------------------------------------------------------
def retrospective_table(X: Sequence[pd.DataFrame], fill_new: float = 1.0,
                        missing_after_departure: bool = False) -> pd.DataFrame:
    """One wide table for all objects with every variable at every decision
    time, named '<variable>@t<k>'.  For an object that has left the risk set,
    a variable keeps its last recorded value and a variable that first appears
    later takes `fill_new` (e.g. 1 = 'not completed').  Such a table can only
    be assembled after t_K; it is the input of the unconstrained reference
    tree and it carries information about the departure itself."""
    ids = X[0].index
    parts, prev = [], None
    for k, xk in enumerate(X, start=1):
        cur = xk.reindex(ids)
        if prev is not None:
            common = [c for c in cur.columns if c in prev.columns]
            cur[common] = cur[common].where(cur[common].notna(), prev[common])
        cur = cur.fillna(fill_new)
        prev = cur
        if missing_after_departure:                    # no entry once the object has left
            cur = cur.copy()
            cur.loc[~cur.index.isin(xk.index)] = np.nan
        parts.append(cur.add_suffix(f"@t{k}"))
    return pd.concat(parts, axis=1)


def time_of_retrospective(node: Node) -> int:
    return int(node.feature.rsplit("@t", 1)[1])


# ----------------------------------------------------------------------------
# 7. Synthetic process with a known structure
# ----------------------------------------------------------------------------
def simulate(n: int = 1000, K: int = 4, m: int = 4, seed: int = 0, gamma: float = 3.0,
             base: Sequence[float] = (-3.0, -3.0, -3.0, -3.0), rho: float = 1.0,
             difficulty: float = -1.2, retake: float = 0.0):
    """Staged process.  In period k each object still at risk attempts m new
    tasks; task j of period k is named 's<k>_<j>' and its state is 1 while it
    is not completed.  Failure probabilities depend on a latent ability, so
    all tasks are correlated.  After period k the object leaves with
    probability sigmoid(base[k] + gamma * state of the key task 's<k>_1'),
    i.e. only the first task of each period drives the departure.  Failed
    tasks are retaken in every later period.  The target is 1 for objects
    that leave within the K periods.
    Returns X (list of stage tables), y, last_stage, y_stage (list)."""
    rng = np.random.default_rng(seed)
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))
    ability = rng.normal(size=n)
    ids = pd.Index([f"o{i:05d}" for i in range(n)], name="id")
    alive = np.ones(n, bool)
    state: Dict[str, np.ndarray] = {}
    X, y_stage = [], []
    last = np.zeros(n, int)
    for k in range(1, K + 1):
        for name in list(state):                       # retakes of open tasks
            again = alive & (state[name] == 1)
            passed = rng.random(n) < sig(retake + rho * ability)
            state[name] = np.where(again & passed, 0, state[name])
        for j in range(1, m + 1):                      # new tasks of period k
            fail = rng.random(n) < sig(difficulty - rho * ability)
            state[f"s{k}_{j}"] = np.where(alive, fail.astype(int), 1)
        last[alive] = k
        X.append(pd.DataFrame({c: v[alive] for c, v in state.items()}, index=ids[alive]).astype(float))
        leave = alive & (rng.random(n) < sig(base[k - 1] + gamma * state[f"s{k}_1"]))
        y_stage.append(pd.Series(leave[alive].astype(int), index=ids[alive]))
        alive = alive & ~leave
    y = pd.Series((~alive).astype(int), index=ids)
    return X, y, pd.Series(last, index=ids), y_stage


# ----------------------------------------------------------------------------
# 8. A standard panel of early-warning policies on one train/test split
# ----------------------------------------------------------------------------
EXTRA_COLUMNS = ("splits", "tci", "relevant_splits", "questions", "rules", "max_path", "mean_path",
                 "repeated_rules", "expanded_splits", "open_defer_cells", "uncovered", "unavailable")  # structure of the fitted policies


def subset(X: Sequence[pd.DataFrame], ids) -> List[pd.DataFrame]:
    ids = pd.Index(ids)
    return [x.loc[x.index.intersection(ids)] for x in X]


def last_stage_of(X: Sequence[pd.DataFrame]) -> pd.Series:
    last = pd.Series(0, index=X[0].index)
    for k, x in enumerate(X, start=1):
        last.loc[x.index] = k
    return last


def run_policies(X, y, train_ids, test_ids, par: Params = None, models=("tcdt", "landmark", "filtered", "retro",
                 "stage1", "logit", "forest", "majority"), fill_new: float = 1.0, seed: int = 0,
                 return_predictions: bool = False, tau_by_model: Optional[Dict[str, float]] = None):
    """Fit every policy on the training objects and evaluate it on the test
    objects.  Returns one row of metrics per policy.

    tcdt     : the temporally consistent tree
    landmark : an independent tree at every decision time, fitted on the whole
               risk set, used as a cascade (flag at the first time risk >= tau)
    filtered : a tree at every decision time, fitted on the objects at risk that
               the earlier trees of the same cascade have not flagged; it differs
               from the TCDT only in that all deferred objects share one tree per
               decision time instead of one subtree per defer cell
    retro    : one unconstrained tree on the retrospective table, applied at the
               end of the window: its decision time is t_K for every object
    retro_path : the same tree applied online: an object is decided as soon as
               every variable on its path is observed, and it receives no alarm
               when its path needs a variable of a time after its departure
    retro_na_path : an unconstrained tree fitted on the retrospective table in
               which the entries after an object's departure are missing rather
               than filled, applied online as retro_path
    survtree : landmark discrete-time survival trees: at every t_k one tree is
               fitted on person-period records of the objects at risk at t_k
               for the remaining periods, with the state known at t_k and the
               period as covariates; the object is flagged at the first t_k at
               which 1 - prod_j (1 - h_j) over the remaining periods reaches tau
    stage1   : the tree of the first decision time only
    logit / forest : logistic regression / random forest at every decision
               time, used as a cascade
    majority : no alarm at all (or always, if events are the majority)
    """
    par = par or Params()
    tau_by_model = tau_by_model or {}
    P_ = lambda name: Params(**{**par.__dict__, "tau": tau_by_model.get(name, par.tau)})
    Xtr, Xte = subset(X, train_ids), subset(X, test_ids)
    ytr, yte = y.loc[Xtr[0].index], y.loc[Xte[0].index]
    last_te = last_stage_of(Xte)
    K = len(X)
    rows, preds = [], {}

    def add(name, pred, stage, **info):
        pred, stage = pred.loc[yte.index], stage.loc[yte.index]
        row = {"model": name, **classification_metrics(yte, pred),
               **timeliness_metrics(yte, pred, stage, last_te), **info}
        for k in range(1, K + 1):                      # where are the true events flagged?
            row[f"events_flagged_t{k}"] = int(((yte == 1) & (pred == 1) & (stage == k)).sum())
            row[f"false_alarms_t{k}"] = int(((yte == 0) & (pred == 1) & (stage == k)).sum())
        rows.append(row); preds[name] = pd.DataFrame({"pred": pred, "stage": stage})

    if "tcdt" in models:
        pt = P_("tcdt")
        t = TCDT(pt).fit(Xtr, ytr)
        p = t.predict(Xte)
        s = t.summary()
        depth = questions_to_leaf(t.root)
        st = structure_tcdt(t)
        open_cells = {l.id for l in t.nodes() if l.kind == "leaf" and l.action == DEFER and l.cont is None}
        add("tcdt", p["pred"], p["stage"], splits=s["splits"], tci=s["tci"],
            relevant_splits=relevant_splits(t.root, pt.tau), questions=float(p["leaf"].map(depth).mean()),
            uncovered=float(p["leaf"].isin(open_cells).mean()), **st)
    if "landmark" in models or "stage1" in models:
        trees = [SingleTree(par, par.maxdepth).fit(x, ytr) for x in Xtr]
        if "landmark" in models:
            tl = P_("landmark").tau
            c = cascade_predict([tr.predict_risk(x) for tr, x in zip(trees, Xte)], tl)
            asked = pd.Series(0.0, index=yte.index)            # tests applied until the alarm or the last stage at risk
            for k, (tr, x) in enumerate(zip(trees, Xte), start=1):
                seen = x.index[(c["stage"].loc[x.index] >= k).to_numpy()]
                asked.loc[seen] += tr.questions(x.loc[seen])
            add("landmark", c["pred"], c["stage"], splits=sum(tr.n_splits() for tr in trees), tci=1.0,
                relevant_splits=sum(relevant_splits(tr.root, tl) for tr in trees), questions=float(asked.mean()),
                **structure_cascade([tr.root for tr in trees], tl))
        if "stage1" in models:
            t1 = P_("stage1").tau
            r = trees[0].predict_risk(Xte[0])
            add("stage1", (r >= t1).astype(int), pd.Series(1, index=r.index),
                splits=trees[0].n_splits(), tci=1.0, relevant_splits=relevant_splits(trees[0].root, t1),
                questions=float(trees[0].questions(Xte[0]).mean()), **structure_cascade([trees[0].root], t1))
    if "filtered" in models:
        pf = P_("filtered")
        f_roots = []
        open_tr = pd.Series(True, index=Xtr[0].index)          # training objects not flagged so far
        pred = pd.Series(0, index=yte.index); stage = pd.Series(0, index=yte.index)
        asked = pd.Series(0.0, index=yte.index); n_splits = n_relevant = 0
        for k, (xtr, xte) in enumerate(zip(Xtr, Xte), start=1):
            tr_ids = xtr.index[open_tr.loc[xtr.index].to_numpy()]
            te_ids = xte.index[(pred.loc[xte.index] == 0).to_numpy()]
            stage.loc[te_ids] = k
            if len(tr_ids) == 0:
                continue
            tree = SingleTree(pf, pf.maxdepth).fit(xtr.loc[tr_ids], ytr)
            f_roots.append(tree.root)
            n_splits += tree.n_splits(); n_relevant += relevant_splits(tree.root, pf.tau)
            open_tr.loc[tr_ids] = (tree.predict_risk(xtr.loc[tr_ids]) < pf.tau).to_numpy()
            if len(te_ids):
                asked.loc[te_ids] += tree.questions(xte.loc[te_ids])
                pred.loc[te_ids] = (tree.predict_risk(xte.loc[te_ids]) >= pf.tau).astype(int).to_numpy()
        add("filtered", pred, stage, splits=n_splits, tci=1.0, relevant_splits=n_relevant, questions=float(asked.mean()),
            **structure_cascade(f_roots, pf.tau))
    if "retro" in models or "retro_path" in models:
        Rtr, Rte = retrospective_table(Xtr, fill_new), retrospective_table(Xte, fill_new)
        depth = None if par.maxdepth is None else par.maxdepth * K
        tr = SingleTree(par, depth).fit(Rtr, ytr)
        common = dict(splits=tr.n_splits(), tci=tci(tr.root, time_of_retrospective))
        if "retro" in models:
            tq = P_("retro").tau
            r = tr.predict_risk(Rte)
            add("retro", (r >= tq).astype(int), pd.Series(K, index=r.index), **common,
                relevant_splits=relevant_splits(tr.root, tq), questions=float(tr.questions(Rte).mean()))
        if "retro_path" in models:
            tq = P_("retro_path").tau
            o = predict_online_wide(tr.root, Xte, tq, time_of_retrospective)
            add("retro_path", o["pred"], o["stage"], **common, relevant_splits=relevant_splits(tr.root, tq),
                questions=float(o["questions"].mean()), unavailable=float(o["unavailable"].mean()))
    if "retro_na_path" in models:
        tq = P_("retro_na_path").tau
        Rna = retrospective_table(Xtr, fill_new, missing_after_departure=True)
        depth = None if par.maxdepth is None else par.maxdepth * K
        tr_na = SingleTree(par, depth).fit(Rna, ytr)
        o = predict_online_wide(tr_na.root, Xte, tq, time_of_retrospective, fill_new)
        add("retro_na_path", o["pred"], o["stage"], splits=tr_na.n_splits(), tci=tci(tr_na.root, time_of_retrospective),
            relevant_splits=relevant_splits(tr_na.root, tq), questions=float(o["questions"].mean()),
            unavailable=float(o["unavailable"].mean()))
    if "survtree" in models:
        ts = P_("survtree").tau
        lm_trees, risks = [], []
        last_tr = last_stage_of(Xtr)
        for k in range(1, K + 1):
            PPk, yk = landmark_person_period(Xtr[k - 1], ytr, last_tr, k, K)
            tree_k = SingleTree(par, None if par.maxdepth is None else par.maxdepth + 1).fit(PPk, yk)
            lm_trees.append(tree_k)
            risks.append(landmark_horizon_risk(tree_k, Xte[k - 1], k, K))
        c = cascade_predict(risks, ts)
        add("survtree", c["pred"], c["stage"], splits=sum(t_.n_splits() for t_ in lm_trees), tci=1.0,
            relevant_splits=float("nan"), questions=float("nan"))
    if "logit" in models or "forest" in models:
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        makers = {"logit": lambda: LogisticRegression(C=1.0, max_iter=2000),
                  "forest": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                           random_state=seed, n_jobs=1)}
        for name in ("logit", "forest"):
            if name not in models:
                continue
            risks = []
            for xtr, xte in zip(Xtr, Xte):
                yk = ytr.loc[xtr.index]
                if yk.nunique() < 2 or len(xte) == 0:
                    risks.append(pd.Series(float(yk.mean()) if len(yk) else 0.0, index=xte.index))
                    continue
                mdl = makers[name]().fit(xtr.fillna(0.0).to_numpy(), yk.to_numpy())
                risks.append(pd.Series(mdl.predict_proba(xte.fillna(0.0).to_numpy())[:, 1], index=xte.index))
            c = cascade_predict(risks, P_(name).tau)
            add(name, c["pred"], c["stage"])
    if "majority" in models:
        maj = int(ytr.mean() >= 0.5)
        add("majority", pd.Series(maj, index=yte.index), pd.Series(1, index=yte.index))
    out = pd.DataFrame(rows)
    return (out, preds) if return_predictions else out


def repeated_cv(X, y, par: Params = None, folds: int = 5, repeats: int = 20, seed: int = 1, **kw) -> pd.DataFrame:
    """Repeated stratified k-fold cross-validation over objects.  Predictions of
    the `folds` test parts are pooled within a repeat, so every repeat yields
    one confusion matrix per model over all objects."""
    from sklearn.model_selection import StratifiedKFold
    ids = X[0].index
    out = []
    for r in range(repeats):
        skf = StratifiedKFold(folds, shuffle=True, random_state=seed + r)
        pooled: Dict[str, List[pd.DataFrame]] = {}
        extra: Dict[str, List[dict]] = {}
        for tr, te in skf.split(ids, y.loc[ids]):
            res, preds = run_policies(X, y, ids[tr], ids[te], par, seed=seed + r, return_predictions=True, **kw)
            for name, p in preds.items():
                pooled.setdefault(name, []).append(p)
            for _, row in res.iterrows():
                extra.setdefault(row["model"], []).append({k: row.get(k) for k in EXTRA_COLUMNS})
        last = last_stage_of(X)
        for name, parts in pooled.items():
            p = pd.concat(parts)
            row = {"repeat": r, "model": name, **classification_metrics(y.loc[p.index], p["pred"]),
                   **timeliness_metrics(y.loc[p.index], p["pred"], p["stage"], last.loc[p.index])}
            for k in range(1, len(X) + 1):
                row[f"events_flagged_t{k}"] = int(((y.loc[p.index] == 1) & (p["pred"] == 1) & (p["stage"] == k)).sum())
                row[f"false_alarms_t{k}"] = int(((y.loc[p.index] == 0) & (p["pred"] == 1) & (p["stage"] == k)).sum())
            ex = pd.DataFrame(extra[name])
            for c in EXTRA_COLUMNS:
                row[c] = ex[c].astype(float).mean()
            out.append(row)
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------
# 9. Serialisation of a fitted tree (for plotting and for the record)
# ----------------------------------------------------------------------------
def tree_to_dict(node: Optional[Node]) -> Optional[dict]:
    """Nested dictionary of a (staged) tree; JSON-serialisable."""
    if node is None:
        return None
    d = {"id": node.id, "stage": node.stage, "n": node.n, "n_pos": node.n_pos,
         "risk": None if node.n == 0 else node.n_pos / node.n, "kind": node.kind}
    if node.kind == "split":
        d.update(feature=node.feature, threshold=node.threshold, p_adj=node.p_adj,
                 left=tree_to_dict(node.left), right=tree_to_dict(node.right))
    else:
        d.update(action=node.action, n_next=node.n_next, cont=tree_to_dict(node.cont))
    return d


# ----------------------------------------------------------------------------
# 10. Online application of a tree fitted on the retrospective table
# ----------------------------------------------------------------------------
def predict_online_wide(root: Node, X: Sequence[pd.DataFrame], tau: float = 0.5,
                        time_of=time_of_retrospective, fill_new: float = 1.0) -> pd.DataFrame:
    """Apply a tree fitted on `retrospective_table` as an online policy.

    An object descends the tree while the variable of the next split has been
    observed for it, i.e. while the variable's decision time s is not after the
    object's last decision time L.  It is decided at the latest decision time
    used on its path (t_1 for a path without splits).  An object whose path
    needs a variable of a time after its departure receives no alarm
    (`unavailable` = 1).  Values for s <= L are those of the retrospective table,
    which at those times contains only information recorded by t_s."""
    R = retrospective_table(X, fill_new)
    last = last_stage_of(X).loc[R.index].to_numpy()
    n = len(R)
    pred, stage, q, unav = np.zeros(n, int), np.ones(n, int), np.zeros(n, int), np.zeros(n, int)

    def rec(nd, idx, s_max, depth):
        if len(idx) == 0:
            return
        if nd.kind == "leaf":
            pred[idx] = int(nd.risk >= tau); stage[idx] = s_max; q[idx] = depth
            return
        s = time_of(nd)
        ok = last[idx] >= s
        bad = idx[~ok]
        unav[bad] = 1; pred[bad] = 0; stage[bad] = last[bad]; q[bad] = depth
        idx = idx[ok]
        v = R[nd.feature].to_numpy(float)[idx]
        left = np.where(np.isnan(v), nd.nan_left, v <= nd.threshold)
        rec(nd.left, idx[left], max(s_max, s), depth + 1)
        rec(nd.right, idx[~left], max(s_max, s), depth + 1)

    rec(root, np.arange(n), 1, 0)
    return pd.DataFrame({"pred": pred, "stage": stage, "questions": q, "unavailable": unav}, index=R.index)


# ----------------------------------------------------------------------------
# 11. Person-period records and a discrete-time survival tree as a policy
# ----------------------------------------------------------------------------
def stage_events(X: Sequence[pd.DataFrame], y: pd.Series) -> List[pd.Series]:
    """Discrete-time targets implied by a horizon target: an object with event
    (y = 1) whose last decision time is L has its event in period L (between
    t_L and t_{L+1}, the last period ending with the horizon); all its earlier
    periods are event-free.  Objects without event contribute zeros."""
    last = last_stage_of(X)
    out = []
    for k, x in enumerate(X, start=1):
        ids = x.index
        out.append(((y.loc[ids] == 1) & (last.loc[ids] == k)).astype(int))
    return out


def _stage_rows(x: pd.DataFrame, k: int, columns, fill_new: float) -> pd.DataFrame:
    z = x.reindex(columns=[c for c in columns if c != "period"])
    new = [c for c in z.columns if c not in x.columns]
    if new:
        z[new] = fill_new                              # variables that appear only later
    z["period"] = float(k)
    return z


def person_period(X: Sequence[pd.DataFrame], y: pd.Series, fill_new: float = 1.0):
    """Stacked person-period table (one row per object and decision time at
    risk) with the period index as a covariate, and its event target."""
    cols = []
    for x in X:
        cols += [c for c in x.columns if c not in cols]
    cols = cols + ["period"]
    ev = stage_events(X, y)
    rows, tgt = [], []
    for k, (x, e) in enumerate(zip(X, ev), start=1):
        z = _stage_rows(x, k, cols, fill_new)
        z.index = [f"{i}|{k}" for i in x.index]
        rows.append(z); tgt.append(pd.Series(e.to_numpy(), index=z.index))
    return pd.concat(rows)[cols], pd.concat(tgt)


def landmark_person_period(xk: pd.DataFrame, y: pd.Series, last: pd.Series, k: int, K: int):
    """Person-period records of the objects at risk at t_k for the periods
    j = k..L_i, with the state known at t_k and the period j as covariates;
    the target is 1 in the period of the event."""
    rows, tgt = [], []
    for j in range(k, K + 1):
        ids = xk.index[(last.loc[xk.index] >= j).to_numpy()]
        z = xk.loc[ids].copy(); z["period"] = float(j)
        z.index = [f"{i}|{j}" for i in ids]
        rows.append(z)
        tgt.append(pd.Series(((y.loc[ids] == 1) & (last.loc[ids] == j)).astype(int).to_numpy(), index=z.index))
    return pd.concat(rows), pd.concat(tgt)


def landmark_horizon_risk(tree: "SingleTree", xk: pd.DataFrame, k: int, K: int) -> pd.Series:
    """1 - prod_{j=k..K} (1 - h(x(t_k), period j)) from a landmark survival tree."""
    surv = pd.Series(1.0, index=xk.index)
    for j in range(k, K + 1):
        z = xk.copy(); z["period"] = float(j)
        surv *= 1.0 - tree.predict_risk(z)
    return 1.0 - surv


def horizon_risk_from_hazard_tree(tree: "SingleTree", X: Sequence[pd.DataFrame], k: int, columns,
                                  fill_new: float = 1.0) -> pd.Series:
    """Risk of an event before the end of the horizon for the objects at risk
    at t_k: 1 - prod_{j >= k} (1 - h(x(t_k), period j)); the state known at t_k
    is carried forward to the later periods."""
    x = X[k - 1]
    surv = pd.Series(1.0, index=x.index)
    for j in range(k, len(X) + 1):
        z = _stage_rows(x, k, columns, fill_new)
        z["period"] = float(j)
        surv *= 1.0 - tree.predict_risk(z[list(columns)])
    return 1.0 - surv


# ----------------------------------------------------------------------------
# 12. Size and shape of a policy (structural traceability)
# ----------------------------------------------------------------------------
def _rule_paths_tcdt(root: Node):
    """(path length, list of variables) for every final cell of a staged tree."""
    out = []
    def rec(nd, depth, vars_):
        if nd.kind == "split":
            rec(nd.left, depth + 1, vars_ + [nd.feature]); rec(nd.right, depth + 1, vars_ + [nd.feature])
        elif nd.cont is not None:
            rec(nd.cont, depth, vars_)
        else:
            out.append((depth, vars_))
    rec(root, 0, [])
    return out


def _summarise_paths(paths) -> Dict[str, float]:
    if not paths:
        return {"rules": 0, "max_path": 0, "mean_path": 0.0, "repeated_rules": 0}
    d = np.array([p[0] for p in paths], float)
    rep = sum(len(set(v)) < len(v) for _, v in paths)
    return {"rules": len(paths), "max_path": int(d.max()), "mean_path": float(d.mean()), "repeated_rules": int(rep)}


def structure_tcdt(t: "TCDT") -> Dict[str, float]:
    """Rules (final cells), longest and mean rule length, rules that test a
    variable twice, and defer cells without a subtree (whose objects are
    cleared without a later test)."""
    out = _summarise_paths(_rule_paths_tcdt(t.root))
    nd = t.nodes()
    out["expanded_splits"] = sum(n.kind == "split" for n in nd)
    out["open_defer_cells"] = sum(n.kind == "leaf" and n.action == DEFER and n.cont is None for n in nd)
    return out


def structure_cascade(roots: Sequence[Node], tau: float, cap: int = 200000) -> Dict[str, float]:
    """Shape of the single tree obtained by expanding a cascade: the tree of the
    next decision time is copied below every cell that does not raise an alarm.
    The expanded tree makes the same decisions as the cascade."""
    K = len(roots)
    def lv_info(root):
        res = []
        def rec(nd, depth, vars_):
            if nd.kind == "split":
                rec(nd.left, depth + 1, vars_ + [nd.feature]); rec(nd.right, depth + 1, vars_ + [nd.feature])
            else:
                res.append((depth, vars_, nd.risk >= tau))
        rec(root, 0, [])
        return res
    info = [lv_info(r) for r in roots]
    splits = [sum(1 for _ in range(len(i) - 1)) for i in info]      # binary tree: splits = leaves - 1
    S = [0] * (K + 1); R = [0] * (K + 1)
    for k in range(K - 1, -1, -1):
        nonflag = sum(1 for d, v, f in info[k] if not f)
        flag = len(info[k]) - nonflag
        if k == K - 1:
            S[k], R[k] = splits[k], len(info[k])
        else:
            S[k] = splits[k] + nonflag * S[k + 1]
            R[k] = flag + nonflag * R[k + 1]
    paths = []
    def enum(k, depth, vars_):
        if len(paths) > cap:
            return
        for d, v, f in info[k]:
            if f or k == K - 1:
                paths.append((depth + d, vars_ + v))
            else:
                enum(k + 1, depth + d, vars_ + v)
    enum(0, 0, [])
    out = _summarise_paths(paths) if len(paths) <= cap else {"rules": R[0], "max_path": float("nan"),
                                                             "mean_path": float("nan"), "repeated_rules": float("nan")}
    out["rules"] = R[0]
    out["expanded_splits"] = S[0]
    out["open_defer_cells"] = 0
    return out


# ----------------------------------------------------------------------------
# 13. Alarms at a given workload, and lead time measured on the calendar
# ----------------------------------------------------------------------------
def alarm_rate(pred) -> float:
    return float(np.asarray(pred).mean())


def choose_tau_for_capacity(X, y, ids, model: str, capacity: float, taus, par: Params = None,
                            folds: int = 5, seed: int = 11, fill_new: float = 1.0):
    """Threshold of one policy whose share of flagged objects, estimated by
    cross-validation inside `ids` (development data only), is closest to
    `capacity`.  The TCDT and the filtered cascade are refitted for every tau,
    because their later trees depend on it.  Returns (tau, table of rates)."""
    from sklearn.model_selection import StratifiedKFold
    ids = pd.Index(ids)
    Xd = subset(X, ids)
    yd = y.loc[Xd[0].index]
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    splits = list(skf.split(yd.index, yd.to_numpy()))
    rows = []
    for tau in taus:
        flagged = 0
        for tr, te in splits:
            res, pr = run_policies(Xd, yd, yd.index[tr], yd.index[te], par, models=(model,), fill_new=fill_new,
                                   seed=seed, return_predictions=True, tau_by_model={model: tau})
            flagged += int(pr[model]["pred"].sum())
        rows.append({"model": model, "tau": tau, "cv_alarm_rate": flagged / len(yd)})
    tab = pd.DataFrame(rows)
    j = int(np.argmin(np.abs(tab["cv_alarm_rate"].to_numpy() - capacity) + 1e-9 * np.arange(len(tab))))
    return float(tab["tau"].iloc[j]), tab


def lead_time_metrics(y, pred, flag_stage, event_time, t_grid, deltas=(0.0,)) -> Dict[str, float]:
    """Calendar lead of the alarms among true events.  alarm time = t_grid at the
    flagging decision time; lead = event time - alarm time.  `actionable_d`
    is the share of all events flagged at least d time units before the event
    (d = 0: strictly before)."""
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    st = np.asarray(flag_stage).astype(int)
    ev = y == 1
    at = np.asarray(t_grid, float)[np.clip(st, 1, len(t_grid)) - 1]
    lead = np.asarray(event_time, float) - at
    hit = ev & (pred == 1)
    out = {}
    for d in deltas:
        ok = hit & ((lead > 0) if d == 0 else (lead >= d))
        out[f"actionable_{d:g}"] = float(ok.sum() / ev.sum()) if ev.any() else float("nan")
    good = hit & (lead > 0)
    out["median_lead"] = float(np.median(lead[good])) if good.any() else float("nan")
    out["mean_lead_time"] = float(np.mean(lead[good])) if good.any() else float("nan")
    return out


# ----------------------------------------------------------------------------
# 14. Hazard mode: out-of-sample assessment
# ----------------------------------------------------------------------------
def interval_brier(p_surv, event, time, delta: float) -> float:
    """Brier score of predicted probabilities of surviving one interval for the
    objects at risk at its start, with inverse probability of censoring
    weights (Graf et al. 1999) for censoring inside the interval.  time: time
    from the start of the interval to the event or censoring, or `delta` if
    the object is still present at the end."""
    p = np.asarray(p_surv, float); e = np.asarray(event, bool); t = np.asarray(time, float)
    cens = (~e) & (t < delta)
    # Kaplan-Meier of the censoring times among the objects at risk
    u = np.unique(t[cens])
    G_at = []
    g = 1.0
    for v in u:
        g *= 1.0 - ((t == v) & cens).sum() / (t >= v).sum()
        G_at.append(g)
    G_at = np.asarray(G_at)
    def G_before(x):                                   # G(x-)
        j = np.searchsorted(u, x, side="left") - 1
        return np.where(j >= 0, G_at[np.clip(j, 0, None)] if len(u) else 1.0, 1.0)
    def G_upto(x):                                     # G(x)
        j = np.searchsorted(u, x, side="right") - 1
        return np.where(j >= 0, G_at[np.clip(j, 0, None)] if len(u) else 1.0, 1.0)
    survived = (~e) & (t >= delta)
    w = np.zeros(len(p))
    w[e] = 1.0 / G_before(t[e])
    w[survived] = 1.0 / G_upto(np.full(survived.sum(), delta))
    Y = survived.astype(float)
    return float(np.sum(w * (Y - p) ** 2) / len(p))


def hazard_predictions(Xtr, ytr_stage, Xte, par: Params = None, time_tr=None, interval_length=None,
                       models=("tcdt_hazard", "km", "pp_tree", "logit_hazard"), fill_new: float = 1.0,
                       pp_depth: Optional[int] = None):
    """One-period hazards h(t_k | state at t_k) for the test objects at risk at
    every t_k from four models fitted on the training objects:
    tcdt_hazard  : the TCDT in hazard mode (log-rank splits and Kaplan-Meier
                   leaf hazards when `time_tr` is given)
    km           : the same with no split (life table / Kaplan-Meier)
    pp_tree      : one discrete-time survival tree on person-period records
                   with the period as a covariate
    logit_hazard : a logistic regression per period (discrete-time hazard model)
    Periods with censoring inside them are left out of the pp_tree and
    logit_hazard training records.  Returns {model: [Series per stage]}."""
    par = par or Params()
    K = len(Xtr)
    out = {}
    if "tcdt_hazard" in models or "km" in models:
        for name, p_ in (("tcdt_hazard", par), ("km", Params(**{**par.__dict__, "maxdepth": 0}))):
            if name not in models:
                continue
            t = TCDT(p_, mode="hazard").fit(Xtr, ytr_stage, time=time_tr, interval_length=interval_length)
            H = t.hazards(Xte)
            out[name] = [H[f"h{k}"].loc[Xte[k - 1].index] for k in range(1, K + 1)]
            if name == "tcdt_hazard":
                out["_tree"] = t
    keep = []
    for k in range(K):
        ids = Xtr[k].index
        if time_tr is None:
            keep.append(ids)
        else:
            tt, ee = time_tr[k].loc[ids], ytr_stage[k].loc[ids]
            keep.append(ids[~((ee == 0) & (tt < interval_length[k])).to_numpy()])
    if "pp_tree" in models:
        cols = []
        for x in Xtr:
            cols += [c for c in x.columns if c not in cols]
        cols += ["period"]
        rows, tgt = [], []
        for k in range(K):
            z = _stage_rows(Xtr[k].loc[keep[k]], k + 1, cols, fill_new)
            z.index = [f"{i}|{k + 1}" for i in keep[k]]
            rows.append(z); tgt.append(pd.Series(ytr_stage[k].loc[keep[k]].to_numpy(), index=z.index))
        PP, yy = pd.concat(rows)[cols], pd.concat(tgt)
        depth = pp_depth if pp_depth is not None else (None if par.maxdepth is None else par.maxdepth * K)
        tr = SingleTree(par, depth).fit(PP, yy)
        out["pp_tree"] = [tr.predict_risk(_stage_rows(Xte[k], k + 1, cols, fill_new)[cols]) for k in range(K)]
        out["_pp_tree"] = tr
    if "logit_hazard" in models:
        from sklearn.linear_model import LogisticRegression
        res = []
        for k in range(K):
            xk, yk = Xtr[k].loc[keep[k]], ytr_stage[k].loc[keep[k]]
            if yk.nunique() < 2:
                res.append(pd.Series(float(yk.mean()), index=Xte[k].index)); continue
            m = LogisticRegression(C=1.0, max_iter=2000).fit(xk.fillna(0.0).to_numpy(), yk.to_numpy())
            res.append(pd.Series(m.predict_proba(Xte[k].fillna(0.0).to_numpy())[:, 1], index=Xte[k].index))
        out["logit_hazard"] = res
    return out


# ----------------------------------------------------------------------------
# 15. Time-penalised tree (Valla 2024) as a policy, via scikit-longitudinal
# ----------------------------------------------------------------------------
def sklearn_tree_to_node(est, columns, stage: int = 0) -> Node:
    """Convert a fitted scikit-learn decision tree (binary target) into Node
    objects, so that the routing and evaluation functions of this module apply."""
    t = est.tree_
    counter = _Counter()
    pos_col = list(est.classes_).index(1) if 1 in list(est.classes_) else None
    def build(i, depth):
        n = int(t.n_node_samples[i])
        v = t.value[i][0]
        frac = (v[pos_col] / v.sum()) if (pos_col is not None and v.sum() > 0) else 0.0
        nd = Node(counter.next(), stage, depth, n, int(round(frac * n)))
        if t.children_left[i] != t.children_right[i]:
            nd.kind, nd.feature, nd.threshold = "split", columns[t.feature[i]], float(t.threshold[i])
            nd.left, nd.right = build(t.children_left[i], depth + 1), build(t.children_right[i], depth + 1)
        return nd
    return build(0, 0)


def tpt_features_group(columns) -> List[List[int]]:
    """Column indices of every variable across its decision times, oldest first
    (columns named '<variable>@t<k>')."""
    groups: Dict[str, List[tuple]] = {}
    for j, c in enumerate(columns):
        v, k = c.rsplit("@t", 1)
        groups.setdefault(v, []).append((int(k), j))
    return [[j for _, j in sorted(g)] for g in groups.values() if len(g) > 1]


def fit_tpt(Rtr: pd.DataFrame, ytr: pd.Series, gamma: float, ccp_alpha: float = 0.0, par: Params = None,
            max_depth: Optional[int] = None, seed: int = 0):
    """Time-penalised tree on the retrospective table (scikit-longitudinal's
    TpTDecisionTreeClassifier); returns the tree as Node objects."""
    from scikit_longitudinal.estimators.trees import TpTDecisionTreeClassifier
    par = par or Params()
    cols = list(Rtr.columns)
    est = TpTDecisionTreeClassifier(gamma=gamma, features_group=tpt_features_group(cols), max_depth=max_depth,
                                    min_samples_split=par.minsplit, min_samples_leaf=par.minbucket,
                                    ccp_alpha=ccp_alpha, random_state=seed)
    est.fit(Rtr.to_numpy(float), ytr.loc[Rtr.index].to_numpy(int))
    return sklearn_tree_to_node(est, cols)


def run_tpt(X, y, train_ids, test_ids, par: Params = None, gammas=(0.0, 0.1, 0.5, 1.0),
            ccp_alphas=(0.0, 0.002, 0.005, 0.01), folds: int = 5, seed: int = 0, fill_new: float = 1.0,
            return_predictions: bool = False):
    """TpT policies with gamma and the pruning level chosen by cross-validated
    accuracy on the training objects only.  'tpt' is applied at the end of the
    window (decision time t_K), 'tpt_path' online with `predict_online_wide`."""
    from sklearn.model_selection import StratifiedKFold
    par = par or Params()
    Xtr, Xte = subset(X, train_ids), subset(X, test_ids)
    ytr, yte = y.loc[Xtr[0].index], y.loc[Xte[0].index]
    K = len(X)
    depth = None if par.maxdepth is None else par.maxdepth * K
    Rtr, Rte = retrospective_table(Xtr, fill_new), retrospective_table(Xte, fill_new)
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    best, grid = None, []
    for g in gammas:
        for a in ccp_alphas:
            hits = 0
            for tr, te in skf.split(Rtr.index, ytr.loc[Rtr.index]):
                root = fit_tpt(Rtr.iloc[tr], ytr, g, a, par, depth, seed)
                lv = {l.id: l for l in leaves(root)}
                r = np.empty(len(te))
                Rv = Rtr.iloc[te]
                for lid, idx in assign(root, Rv).items():
                    r[idx] = lv[lid].risk
                hits += int(((r >= par.tau).astype(int) == ytr.loc[Rv.index].to_numpy()).sum())
            grid.append({"gamma": g, "ccp_alpha": a, "cv_accuracy": hits / len(Rtr)})
            if best is None or hits / len(Rtr) > best[2] + 1e-12:
                best = (g, a, hits / len(Rtr))
    root = fit_tpt(Rtr, ytr, best[0], best[1], par, depth, seed)
    last_te = last_stage_of(Xte)
    lv = {l.id: l for l in leaves(root)}
    r = pd.Series(np.nan, index=Rte.index)
    for lid, idx in assign(root, Rte).items():
        r.iloc[idx] = lv[lid].risk
    n_spl = sum(1 for _ in _iter_splits(root))
    rows, preds = [], {}
    o = predict_online_wide(root, Xte, par.tau, time_of_retrospective, fill_new)
    for name, pred, stage, extra in (
            ("tpt", (r >= par.tau).astype(int), pd.Series(K, index=r.index), {}),
            ("tpt_path", o["pred"], o["stage"], {"unavailable": float(o["unavailable"].mean())})):
        pred, stage = pred.loc[yte.index], stage.loc[yte.index]
        row = {"model": name, **classification_metrics(yte, pred), **timeliness_metrics(yte, pred, stage, last_te),
               "splits": n_spl, "tci": tci(root, time_of_retrospective), "gamma": best[0], "ccp_alpha": best[1], **extra}
        for k in range(1, K + 1):
            row[f"events_flagged_t{k}"] = int(((yte == 1) & (pred == 1) & (stage == k)).sum())
            row[f"false_alarms_t{k}"] = int(((yte == 0) & (pred == 1) & (stage == k)).sum())
        rows.append(row); preds[name] = pd.DataFrame({"pred": pred, "stage": stage})
    out = pd.DataFrame(rows)
    return (out, preds, pd.DataFrame(grid), root) if return_predictions else out


def _iter_splits(nd):
    if nd is None or nd.kind != "split":
        return
    yield nd
    yield from _iter_splits(nd.left)
    yield from _iter_splits(nd.right)
