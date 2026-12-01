"""The time-penalised tree of Valla (2024) as a policy, via scikit-longitudinal.

The time-penalised tree grows a classification tree on longitudinal covariates
whose split gain is discounted with the time distance between the measurement
wave of a candidate split and that of its parent.  It is fitted on the
retrospective table and applied either at the end of the window or online.
This module needs ``scikit-longitudinal`` (Python 3.10; see the documentation
for the separate environment used in the paper).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .ctree import Node, Params, _Counter, assign, leaves
from .data import last_stage_of, retrospective_table, subset, time_of_retrospective
from .metrics import classification_metrics, timeliness_metrics
from .policies import _retro_fn, predict_online_wide
from .structure import iter_splits, tci

__all__ = ["sklearn_tree_to_node", "tpt_features_group", "fit_tpt", "run_tpt"]


def sklearn_tree_to_node(est, columns, stage: int = 0) -> Node:
    """Convert a fitted scikit-learn decision tree (binary target) into :class:`Node` objects."""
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
    (columns named ``'<variable>@t<k>'``)."""
    groups: Dict[str, List[tuple]] = {}
    for j, c in enumerate(columns):
        v, k = c.rsplit("@t", 1)
        groups.setdefault(v, []).append((int(k), j))
    return [[j for _, j in sorted(g)] for g in groups.values() if len(g) > 1]


def fit_tpt(Rtr: pd.DataFrame, ytr: pd.Series, gamma: float, ccp_alpha: float = 0.0, par: Params = None,
            max_depth: Optional[int] = None, seed: int = 0) -> Node:
    """Time-penalised tree on the retrospective table; returns the tree as :class:`Node` objects."""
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
            return_predictions: bool = False, retrospective=None):
    """Time-penalised tree policies with the penalty and pruning level chosen by
    cross-validated accuracy on the training objects only.

    ``tpt`` is applied at the end of the window (decision time ``t_K``) and
    ``tpt_path`` online with :func:`~tcdtree.policies.predict_online_wide`.
    """
    from sklearn.model_selection import StratifiedKFold
    rt = _retro_fn(retrospective) if retrospective is not None else retrospective_table
    par = par or Params()
    Xtr, Xte = subset(X, train_ids), subset(X, test_ids)
    ytr, yte = y.loc[Xtr[0].index], y.loc[Xte[0].index]
    K = len(X)
    depth = None if par.maxdepth is None else par.maxdepth * K
    Rtr, Rte = rt(Xtr, fill_new), rt(Xte, fill_new)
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
    n_spl = sum(1 for _ in iter_splits(root))
    rows, preds = [], {}
    o = predict_online_wide(root, Xte, par.tau, time_of_retrospective, fill_new, retrospective=rt)
    for name, pred, stage, extra in (
            ("tpt", (r >= par.tau).astype(int), pd.Series(K, index=r.index), {}),
            ("tpt_path", o["pred"], o["stage"], {"unavailable": float(o["unavailable"].mean())})):
        pred, stage = pred.loc[yte.index], stage.loc[yte.index]
        row = {"model": name, **classification_metrics(yte, pred), **timeliness_metrics(yte, pred, stage, last_te),
               "splits": n_spl, "tci": tci(root, time_of_retrospective), "gamma": best[0], "ccp_alpha": best[1],
               **extra}
        for k in range(1, K + 1):
            row[f"events_flagged_t{k}"] = int(((yte == 1) & (pred == 1) & (stage == k)).sum())
            row[f"false_alarms_t{k}"] = int(((yte == 0) & (pred == 1) & (stage == k)).sum())
        rows.append(row)
        preds[name] = pd.DataFrame({"pred": pred, "stage": stage})
    out = pd.DataFrame(rows)
    return (out, preds, pd.DataFrame(grid), root) if return_predictions else out
