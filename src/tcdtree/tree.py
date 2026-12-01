"""The temporally consistent decision tree (TCDT) and the single trees of the cascades."""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .ctree import CLEAR, DEFER, FLAG, Node, Params, _Counter, assign, grow, leaves, route
from .data import StagedData
from .structure import questions_to_leaf, relevant_splits, tci

__all__ = ["TCDT", "SingleTree", "cascade_predict", "tree_to_dict", "node_to_dict", "node_from_dict"]

_ACTION_TEXT = {FLAG: "alarm", DEFER: "defer", CLEAR: "no alarm"}


class TCDT:
    """Temporally consistent decision tree.

    A single binary tree organised in stages, one per decision time.  The splits
    of stage ``k`` test only variables known at ``t_k``; the subtree of a stage is
    grown on the objects that earlier stages left undecided and that are still
    at risk; every cell raises the alarm (FLAG), defers the decision to the next
    decision time (DEFER) or, at the last decision time, clears the object
    (CLEAR).  Within a stage the tree is grown by conditional inference.

    Parameters
    ----------
    params : Params or dict, optional
        Growth and warning parameters; keyword arguments override single fields
        (``alpha``, ``minsplit``, ``minbucket``, ``maxdepth``, ``tau``,
        ``bonferroni``).
    mode : {"warning", "hazard"}
        ``"warning"``: one target per object (event within the horizon); FLAG
        cells are final and DEFER cells are refined at the next decision time on
        the objects still at risk.  ``"hazard"``: one target per object and stage
        (event in the period that follows ``t_k``); no cell is final, so the
        stages form a nested partition of the successive risk sets and the cell
        values are discrete-time (Kaplan-Meier) hazards.

    Examples
    --------
    >>> import tcdtree as tc
    >>> data = tc.datasets.make_key_task_process(n=500, seed=1)
    >>> model = tc.TCDT(maxdepth=1).fit(data)
    >>> model.summary()["tci"]
    1.0
    """

    def __init__(self, params: Union[Params, dict, None] = None, mode: str = "warning", **kwargs):
        self.par = Params.from_any(params, **kwargs)
        if mode not in ("warning", "hazard"):
            raise ValueError("mode must be 'warning' or 'hazard'")
        self.mode = mode

    @property
    def params(self) -> Params:
        return self.par

    def __repr__(self) -> str:
        p = self.par
        state = "unfitted" if not hasattr(self, "root") else f"fitted, K={self.K}, splits={self.summary()['splits']}"
        return (f"TCDT(mode={self.mode!r}, alpha={p.alpha}, minsplit={p.minsplit}, minbucket={p.minbucket}, "
                f"maxdepth={p.maxdepth}, tau={p.tau}; {state})")

    # -- fitting ------------------------------------------------------------
    def fit(self, X: Union[StagedData, Sequence[pd.DataFrame]], y=None,
            time: Optional[Sequence[pd.Series]] = None, interval_length: Optional[Sequence[float]] = None):
        """Fit the staged tree.

        Parameters
        ----------
        X : StagedData or list of DataFrame
            ``X[k-1]``: state vectors known at ``t_k``, one row per object at risk at
            ``t_k`` (index = object id).  With a :class:`StagedData` the targets are
            taken from it when ``y`` is not given.
        y : Series or list of Series
            Warning mode: the target of every object (objects without a resolved
            target must not appear in ``X``).  Hazard mode: one Series per stage,
            indexed like ``X[k-1]``.
        time : list of Series, optional
            Hazard mode with censoring inside the periods: time from ``t_k`` to the
            event or to censoring, or the period length if the object is still
            present at ``t_{k+1}``.  An object censored inside period ``k`` belongs
            to ``X[k-1]`` but not to ``X[k]``.
        interval_length : list of float, optional
            Period lengths (required with ``time``).
        """
        if isinstance(X, StagedData):
            data = X
            if self.mode == "warning":
                if y is None:
                    data = data.resolved_data()
                    y = data.y
            else:
                if y is None:
                    y = data.y_stage if data.y_stage is not None else data.stage_events()
                if time is None and data.time is not None and data.y_stage is not None:
                    time, interval_length = data.time, data.interval_length
            self.names_ = dict(data.names)
            self.times_ = None if data.times is None else list(data.times)
            X = data.X
        else:
            self.names_ = getattr(self, "names_", {})
            self.times_ = getattr(self, "times_", None)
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
    @staticmethod
    def _tables(X):
        return X.X if isinstance(X, StagedData) else X

    def predict(self, X: Union[StagedData, Sequence[pd.DataFrame]]) -> pd.DataFrame:
        """Online application.

        Every object enters at ``t_1`` and moves on while it is deferred and still
        present in the next risk set.  Returns a DataFrame indexed by object with
        columns ``pred`` (1 = alarm raised), ``stage`` (decision time of the last
        cell reached, the alarm time if flagged), ``action``, ``leaf`` (cell id)
        and ``risk`` (training risk of that cell).
        """
        X = self._tables(X)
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

    def predict_slow(self, X) -> pd.DataFrame:
        """Object-by-object version of :meth:`predict`, kept as a readable reference."""
        X = self._tables(X)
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
            rec["pred"].append(int(leaf.action == FLAG))
            rec["stage"].append(k)
            rec["action"].append(leaf.action)
            rec["leaf"].append(leaf.id)
            rec["risk"].append(leaf.risk)
        return pd.DataFrame(rec, index=ids)

    def hazards(self, X) -> pd.DataFrame:
        """Hazard mode: cell hazard of every object at every stage it is at risk.

        Columns ``h1..hK`` (NaN after the object has left).  An object reaching a
        cell without subtree receives the pooled hazard of the next stage; their
        number is stored in ``n_fallback_``.
        """
        assert self.mode == "hazard"
        X = self._tables(X)
        ids = X[0].index
        H = pd.DataFrame(np.nan, index=ids, columns=[f"h{k}" for k in range(1, self.K + 1)])
        present = [set(x.index) for x in X]
        fallback = self.stage_hazards()
        self.n_fallback_ = 0
        for i in ids:
            node, k = self.root, 1
            while i in present[k - 1]:
                if node is None:                       # cell without subtree: no training object reached t_k
                    H.at[i, f"h{k}"] = fallback[k - 1]
                    self.n_fallback_ += 1
                else:
                    leaf = route(node, X[k - 1].loc[i])
                    H.at[i, f"h{k}"] = leaf.risk
                    node = leaf.cont
                k += 1
                if k > self.K:
                    break
        return H

    def survival(self, X) -> pd.DataFrame:
        """Hazard mode: estimated probability of no event beyond ``t_{k+1}``.

        ``S_k = prod_{j <= k} (1 - h_j)`` along the cells of the object; the
        cells become known one decision time after the other, so the columns
        ``S1..SK`` describe the course of an object as it unfolds.
        """
        H = self.hazards(X)
        S = (1.0 - H).cumprod(axis=1, skipna=False)
        S.columns = [f"S{k}" for k in range(1, self.K + 1)]
        return S

    def stage_hazards(self) -> List[float]:
        """Hazard of every period pooled over the cells of the stage."""
        out = []
        for k in range(1, self.K + 1):
            cells = [n for n in self.nodes() if n.kind == "leaf" and n.stage == k]
            n = sum(c.n for c in cells)
            out.append(sum(c.risk * c.n for c in cells) / n if n else float("nan"))
        return out

    # -- explanation --------------------------------------------------------
    def _name(self, f, names=None):
        names = names if names is not None else getattr(self, "names_", {})
        return names.get(f, f)

    def explain(self, object_id, X, names: Optional[Dict[str, str]] = None) -> pd.DataFrame:
        """The path of one object: every test it answered and its final action.

        Returns one row per split test (decision time, variable, value, threshold,
        answer) and a last row with the action of the cell reached.
        """
        X = self._tables(X)
        present = [set(x.index) for x in X]
        rows = []
        node, k = self.root, 1
        while True:
            x = X[k - 1].loc[object_id]
            nd = node
            while nd.kind == "split":
                v = x[nd.feature]
                go_left = nd.nan_left if pd.isna(v) else v <= nd.threshold
                rows.append({"decision time": k, "variable": self._name(nd.feature, names), "value": v,
                             "test": f"<= {nd.threshold:g}", "answer": "yes" if go_left else "no",
                             "n": nd.n, "risk": nd.risk})
                nd = nd.left if go_left else nd.right
            if nd.action == DEFER and nd.cont is not None and k < len(X) and object_id in present[k]:
                rows.append({"decision time": k, "variable": "(cell)", "value": np.nan, "test": "",
                             "answer": "defer", "n": nd.n, "risk": nd.risk})
                node, k = nd.cont, k + 1
                continue
            final = _ACTION_TEXT.get(nd.action, nd.action)
            if nd.action == DEFER:
                if k < len(X) and object_id not in present[k]:
                    final = f"no alarm (left before t{k + 1})"
                else:
                    final = "no alarm (cell without subtree)"
            rows.append({"decision time": k, "variable": "(cell)", "value": np.nan, "test": "",
                         "answer": final, "n": nd.n, "risk": nd.risk})
            break
        return pd.DataFrame(rows)

    def rules(self, names: Optional[Dict[str, str]] = None, digits: int = 3) -> pd.DataFrame:
        """All decision rules of the staged tree, one row per final cell.

        A rule lists the conditions in the order in which they are checked, each
        with its decision time, and the decision of the cell it leads to.
        """
        rows = []

        def fmt(v):
            return f"{v:.{digits}g}"

        def rec(nd, conds):
            if nd.kind == "split":
                rec(nd.left, conds + [f"[t{nd.stage}] {self._name(nd.feature, names)} <= {fmt(nd.threshold)}"])
                rec(nd.right, conds + [f"[t{nd.stage}] {self._name(nd.feature, names)} > {fmt(nd.threshold)}"])
            elif nd.cont is not None:
                rec(nd.cont, conds)
            else:
                if nd.action == FLAG:
                    dec = f"alarm at t{nd.stage}"
                elif nd.action == CLEAR or nd.action == DEFER:
                    dec = f"no alarm (t{nd.stage})"
                else:                                   # hazard mode
                    dec = f"hazard {nd.risk:.3f} (t{nd.stage})"
                rows.append({"rule": len(rows) + 1, "conditions": " and ".join(conds) if conds else "all objects",
                             "decision": dec, "n": nd.n, "risk": nd.risk, "stage": nd.stage})

        rec(self.root, [])
        return pd.DataFrame(rows).set_index("rule")

    # -- description --------------------------------------------------------
    def nodes(self) -> List[Node]:
        """All nodes of the staged tree, depth first."""
        out = []

        def rec(nd):
            if nd is None:
                return
            out.append(nd)
            if nd.kind == "split":
                rec(nd.left)
                rec(nd.right)
            else:
                rec(nd.cont)

        rec(self.root)
        return out

    def summary(self) -> Dict[str, float]:
        """Splits, decision cells, alarm cells, temporal consistency index and
        the number of splits that change an action or a later rule."""
        nd = self.nodes()
        final = [n for n in nd if n.kind == "leaf" and n.action in (FLAG, CLEAR)]
        return {"splits": sum(n.kind == "split" for n in nd),
                "decision_leaves": len(final),
                "flag_leaves": sum(n.action == FLAG for n in final),
                "tci": tci(self.root, lambda n: n.stage),
                "relevant_splits": relevant_splits(self.root, self.par.tau)}

    def to_text(self, names: Dict[str, str] = None, fmt=None) -> str:
        """Indented rule listing of the whole staged tree."""
        names = names if names is not None else getattr(self, "names_", {})
        fmt = fmt or (lambda f, thr, left: f"{names.get(f, f)} {'<=' if left else '>'} {thr:g}")
        lines = []

        def rec(nd, ind):
            pad = "  " * ind
            if nd.kind == "split":
                pv = "p<1e-16" if nd.p_adj is not None and nd.p_adj <= 0 else f"p={nd.p_adj:.2g}"
                lines.append(f"{pad}[t{nd.stage}] {fmt(nd.feature, nd.threshold, True)}   (n={nd.n}, {pv})")
                rec(nd.left, ind + 1)
                lines.append(f"{pad}[t{nd.stage}] {fmt(nd.feature, nd.threshold, False)}")
                rec(nd.right, ind + 1)
            else:
                tag = {FLAG: "FLAG", DEFER: "defer", CLEAR: "clear"}.get(nd.action, "cell")
                extra = f", at risk at t{nd.stage + 1}: {nd.n_next}" if nd.action == DEFER else ""
                lines.append(f"{pad}-> {tag} at t{nd.stage}: n={nd.n}, risk={nd.risk:.3f}{extra}")
                if nd.cont is not None:
                    rec(nd.cont, ind + 1)

        rec(self.root, 0)
        return "\n".join(lines)

    def questions(self, X) -> pd.Series:
        """Number of split tests applied to every object until its final decision."""
        p = self.predict(X)
        return p["leaf"].map(questions_to_leaf(self.root)).astype(float)

    # -- visual output ------------------------------------------------------
    def plot(self, ax=None, names: Optional[Dict[str, str]] = None, **kw):
        """Draw the staged tree with matplotlib (see :func:`tcdtree.viz.plot_tree`)."""
        from .viz import plot_tree
        return plot_tree(self, ax=ax, names=names, **kw)

    def to_tikz(self, names: Optional[Dict[str, str]] = None, **kw) -> str:
        """TikZ code of the staged tree (see :func:`tcdtree.tikz.tree_to_tikz`)."""
        from .tikz import tree_to_tikz
        return tree_to_tikz(self, names=names, **kw)

    # -- persistence --------------------------------------------------------
    def to_dict(self) -> dict:
        """Complete, JSON-serialisable description of the fitted tree."""
        return {"format": "tcdtree", "version": 1, "mode": self.mode, "params": self.par.__dict__.copy(),
                "K": self.K, "features": self.features_, "names": getattr(self, "names_", {}),
                "times": getattr(self, "times_", None), "root": node_to_dict(self.root)}

    @classmethod
    def from_dict(cls, d: dict) -> TCDT:
        t = cls(Params(**d["params"]), mode=d["mode"])
        t.K, t.features_ = d["K"], d["features"]
        t.names_, t.times_ = d.get("names", {}), d.get("times")
        t.root = node_from_dict(d["root"])
        return t

    def to_json(self, path=None, **kw) -> Optional[str]:
        s = json.dumps(self.to_dict(), **{"indent": 1, **kw})
        if path is None:
            return s
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(s)
        return None

    @classmethod
    def from_json(cls, path_or_text) -> TCDT:
        text = str(path_or_text)
        if not text.lstrip().startswith("{"):
            with open(path_or_text, encoding="utf-8") as fh:
                text = fh.read()
        return cls.from_dict(json.loads(text))


# ----------------------------------------------------------------------------
# A single (unstaged) conditional-inference tree and cascades of them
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
        def rec(nd):
            return 0 if nd.kind == "leaf" else 1 + rec(nd.left) + rec(nd.right)
        return rec(self.root)

    def questions(self, X: pd.DataFrame) -> pd.Series:
        """Number of split tests applied to every row of X."""
        q, depth = np.zeros(len(X)), questions_to_leaf(self.root)
        for lid, idx in assign(self.root, X).items():
            q[idx] = depth[lid]
        return pd.Series(q, index=X.index)


def cascade_predict(risk_by_stage: Sequence[pd.Series], tau: float = 0.5) -> pd.DataFrame:
    """Turn stage-wise risk scores into an early-warning policy.

    Each score is defined on its own risk set; an object is flagged at the first
    decision time at which its risk reaches ``tau``.
    """
    ids = risk_by_stage[0].index
    pred = pd.Series(0, index=ids)
    stage = pd.Series(0, index=ids)
    for k, r in enumerate(risk_by_stage, start=1):
        r = r.reindex(ids)
        at_risk = r.notna() & (pred == 0)
        stage[at_risk] = k
        pred[at_risk & (r >= tau)] = 1
    return pd.DataFrame({"pred": pred, "stage": stage})


# ----------------------------------------------------------------------------
# Serialisation
# ----------------------------------------------------------------------------
def tree_to_dict(node: Optional[Node]) -> Optional[dict]:
    """Nested dictionary of a (staged) tree in the compact format of the paper scripts."""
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


def _plain(v):
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def node_to_dict(node: Optional[Node]) -> Optional[dict]:
    """Complete nested dictionary of a node and everything below it."""
    if node is None:
        return None
    d = {k: _plain(getattr(node, k)) for k in ("id", "stage", "depth", "n", "n_pos", "kind", "feature",
                                                "threshold", "p_adj", "stat", "nan_left", "action", "n_next",
                                                "h", "n_cens")}
    d["left"], d["right"], d["cont"] = node_to_dict(node.left), node_to_dict(node.right), node_to_dict(node.cont)
    return d


def node_from_dict(d: Optional[dict]) -> Optional[Node]:
    if d is None:
        return None
    kw = {k: v for k, v in d.items() if k not in ("left", "right", "cont")}
    nd = Node(**kw)
    nd.left, nd.right, nd.cont = node_from_dict(d.get("left")), node_from_dict(d.get("right")), node_from_dict(d.get("cont"))
    return nd
