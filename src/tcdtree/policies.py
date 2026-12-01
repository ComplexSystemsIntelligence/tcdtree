"""Early-warning policies on shrinking risk sets and the comparison protocol.

All policies receive the same state tables and are evaluated on the same
objects.  Besides the temporally consistent decision tree (``tcdt``), the panel
contains:

``landmark``
    an independent conditional-inference tree at every decision time, fitted on
    the whole risk set and used as a cascade (flag at the first decision time at
    which the leaf risk reaches ``tau``);
``filtered``
    a tree at every decision time fitted on the objects at risk that the earlier
    trees left unflagged; it differs from the TCDT only in that all deferred
    objects share one tree per decision time instead of one subtree per cell;
``survtree``
    landmark discrete-time survival trees on person-period records, flagging when
    the implied risk before the end of the horizon reaches ``tau``;
``logit``, ``forest``
    L2-regularised logistic regressions and random forests used as cascades;
``stage1``
    the tree of the first decision time alone;
``retro``, ``retro_path``, ``retro_na_path``
    an unconstrained tree fitted on the retrospective table, applied at the end
    of the window (``retro``) or online (``retro_path``; ``retro_na_path`` is
    fitted on the table in which entries after a departure are missing);
``majority``
    no alarm at all (or always, if events are the majority).
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .ctree import DEFER, Node, Params
from .data import StagedData, _stage_rows, landmark_person_period, last_stage_of, retrospective_table, subset, time_of_retrospective
from .metrics import classification_metrics, timeliness_metrics
from .structure import questions_to_leaf, relevant_splits, structure_cascade, structure_tcdt, tci
from .tree import TCDT, SingleTree, cascade_predict

__all__ = [
    "POLICIES", "POLICY_LABELS", "TIME_RESPECTING", "EXTRA_COLUMNS", "run_policies", "repeated_cv",
    "predict_online_wide", "landmark_horizon_risk", "horizon_risk_from_hazard_tree", "choose_tau_for_capacity",
    "wide_table_builder", "compare_policies",
]

#: Default panel of :func:`run_policies`.
POLICIES = ("tcdt", "landmark", "filtered", "retro", "stage1", "logit", "forest", "majority")
#: Policies that use only what is known at each decision time.
TIME_RESPECTING = ("tcdt", "landmark", "filtered", "survtree", "logit", "forest", "stage1")
POLICY_LABELS = {
    "tcdt": "TCDT", "landmark": "Landmark cascade", "filtered": "Filtered cascade",
    "survtree": "Landmark survival trees", "logit": "Logistic cascade", "forest": "Forest cascade",
    "stage1": "First-stage tree", "retro_path": "Unconstrained tree, online", "retro": "Unconstrained tree, end of window",
    "retro_na_path": "Unconstrained tree (missing after departure), online", "tpt_path": "Time-penalised tree, online",
    "tpt": "Time-penalised tree, end of window", "majority": "Majority rule",
}
#: Structure columns of the fitted policies.
EXTRA_COLUMNS = ("splits", "tci", "relevant_splits", "questions", "rules", "max_path", "mean_path",
                 "repeated_rules", "expanded_splits", "open_defer_cells", "uncovered", "unavailable")


def wide_table_builder(wide: pd.DataFrame) -> Callable:
    """Retrospective-table builder from a precomputed wide table.

    ``wide`` holds every variable at every decision time (``'<var>@t<k>'``) for all
    objects, for example computed from raw logs.  The builder returns its rows
    for the objects of ``X`` and, with ``missing_after_departure``, blanks the
    entries of decision times after an object's departure.
    """
    def rt(X, fill_new=1.0, missing_after_departure=False):
        R = wide.loc[X[0].index].copy()
        if missing_after_departure:
            for k, xk in enumerate(X, start=1):
                cols = [c for c in R.columns if c.endswith(f"@t{k}")]
                R.loc[~R.index.isin(xk.index), cols] = np.nan
        return R
    return rt


def _retro_fn(retrospective) -> Callable:
    if retrospective is None:
        return retrospective_table
    if isinstance(retrospective, pd.DataFrame):
        return wide_table_builder(retrospective)
    if callable(retrospective):
        return retrospective
    raise TypeError("retrospective must be None, a DataFrame or a callable")


# ----------------------------------------------------------------------------
# Online application of a retrospective tree
# ----------------------------------------------------------------------------
def predict_online_wide(root: Node, X: Sequence[pd.DataFrame], tau: float = 0.5,
                        time_of=time_of_retrospective, fill_new: float = 1.0, retrospective=None) -> pd.DataFrame:
    """Apply a tree fitted on the retrospective table as an online policy.

    An object descends the tree while the variable of the next split has been
    observed for it, that is while the variable's decision time ``s`` is not
    after the object's last decision time ``L``.  It is decided at the latest
    decision time used on its path (``t_1`` for a path without splits).  An object
    whose path needs a variable of a time after its departure receives no alarm
    (``unavailable = 1``).
    """
    R = _retro_fn(retrospective)(X, fill_new)
    last = last_stage_of(X).loc[R.index].to_numpy()
    n = len(R)
    pred, stage, q, unav = np.zeros(n, int), np.ones(n, int), np.zeros(n, int), np.zeros(n, int)

    def rec(nd, idx, s_max, depth):
        if len(idx) == 0:
            return
        if nd.kind == "leaf":
            pred[idx] = int(nd.risk >= tau)
            stage[idx] = s_max
            q[idx] = depth
            return
        s = time_of(nd)
        ok = last[idx] >= s
        bad = idx[~ok]
        unav[bad] = 1
        pred[bad] = 0
        stage[bad] = last[bad]
        q[bad] = depth
        idx = idx[ok]
        v = R[nd.feature].to_numpy(float)[idx]
        left = np.where(np.isnan(v), nd.nan_left, v <= nd.threshold)
        rec(nd.left, idx[left], max(s_max, s), depth + 1)
        rec(nd.right, idx[~left], max(s_max, s), depth + 1)

    rec(root, np.arange(n), 1, 0)
    return pd.DataFrame({"pred": pred, "stage": stage, "questions": q, "unavailable": unav}, index=R.index)


# ----------------------------------------------------------------------------
# Landmark survival trees
# ----------------------------------------------------------------------------
def landmark_horizon_risk(tree: SingleTree, xk: pd.DataFrame, k: int, K: int) -> pd.Series:
    """``1 - prod_{j=k..K} (1 - h(x(t_k), period j))`` from a landmark survival tree."""
    surv = pd.Series(1.0, index=xk.index)
    for j in range(k, K + 1):
        z = xk.copy()
        z["period"] = float(j)
        surv *= 1.0 - tree.predict_risk(z)
    return 1.0 - surv


def horizon_risk_from_hazard_tree(tree: SingleTree, X: Sequence[pd.DataFrame], k: int, columns,
                                  fill_new: float = 1.0) -> pd.Series:
    """Risk of an event before the end of the horizon for the objects at risk at ``t_k``;
    the state known at ``t_k`` is carried forward to the later periods."""
    x = X[k - 1]
    surv = pd.Series(1.0, index=x.index)
    for j in range(k, len(X) + 1):
        z = _stage_rows(x, k, columns, fill_new)
        z["period"] = float(j)
        surv *= 1.0 - tree.predict_risk(z[list(columns)])
    return 1.0 - surv


# ----------------------------------------------------------------------------
# The panel of policies on one train/test split
# ----------------------------------------------------------------------------
def run_policies(X, y, train_ids, test_ids, par: Params = None, models=POLICIES, fill_new: float = 1.0,
                 seed: int = 0, return_predictions: bool = False, tau_by_model: Optional[Dict[str, float]] = None,
                 retrospective=None):
    """Fit every policy on the training objects and evaluate it on the test objects.

    Parameters
    ----------
    X : list of DataFrame or StagedData
        State tables of all objects.
    y : Series
        Warning target (event within the horizon) of the objects in ``X``.
    train_ids, test_ids : index-like
        Objects used for fitting and for evaluation.
    par : Params
        Parameters of all trees (and the threshold ``tau``).
    models : sequence of str
        Policies to run (see the module documentation).
    fill_new : float
        Value of a variable that appears only later, in the retrospective and
        person-period tables.
    seed : int
        Random state of the random forests.
    return_predictions : bool
        Also return the alarms of every policy (``pred`` and ``stage``).
    tau_by_model : dict, optional
        Policy-specific thresholds.
    retrospective : None, DataFrame or callable
        How the retrospective table is built: carried-forward state tables
        (default), a precomputed wide table of all objects (for example from raw
        logs), or a function ``f(X, fill_new, missing_after_departure)``.

    Returns
    -------
    DataFrame
        One row of metrics per policy: classification metrics, timely and ahead
        sensitivity, events and false alarms per decision time, and structure
        measures.  With ``return_predictions`` a tuple ``(metrics, predictions)``.
    """
    if isinstance(X, StagedData):
        if y is None:
            y = X.y
        X = X.X
    rt = _retro_fn(retrospective)
    par = par or Params()
    tau_by_model = tau_by_model or {}

    def P_(name):
        return Params(**{**par.__dict__, "tau": tau_by_model.get(name, par.tau)})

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
        rows.append(row)
        preds[name] = pd.DataFrame({"pred": pred, "stage": stage})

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
            asked = pd.Series(0.0, index=yte.index)    # tests applied until the alarm or the last stage at risk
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
        open_tr = pd.Series(True, index=Xtr[0].index)  # training objects not flagged so far
        pred = pd.Series(0, index=yte.index)
        stage = pd.Series(0, index=yte.index)
        asked = pd.Series(0.0, index=yte.index)
        n_splits = n_relevant = 0
        for k, (xtr, xte) in enumerate(zip(Xtr, Xte), start=1):
            tr_ids = xtr.index[open_tr.loc[xtr.index].to_numpy()]
            te_ids = xte.index[(pred.loc[xte.index] == 0).to_numpy()]
            stage.loc[te_ids] = k
            if len(tr_ids) == 0:
                continue
            tree = SingleTree(pf, pf.maxdepth).fit(xtr.loc[tr_ids], ytr)
            f_roots.append(tree.root)
            n_splits += tree.n_splits()
            n_relevant += relevant_splits(tree.root, pf.tau)
            open_tr.loc[tr_ids] = (tree.predict_risk(xtr.loc[tr_ids]) < pf.tau).to_numpy()
            if len(te_ids):
                asked.loc[te_ids] += tree.questions(xte.loc[te_ids])
                pred.loc[te_ids] = (tree.predict_risk(xte.loc[te_ids]) >= pf.tau).astype(int).to_numpy()
        add("filtered", pred, stage, splits=n_splits, tci=1.0, relevant_splits=n_relevant,
            questions=float(asked.mean()), **structure_cascade(f_roots, pf.tau))
    if "retro" in models or "retro_path" in models:
        Rtr, Rte = rt(Xtr, fill_new), rt(Xte, fill_new)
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
            o = predict_online_wide(tr.root, Xte, tq, time_of_retrospective, fill_new, retrospective=rt)
            add("retro_path", o["pred"], o["stage"], **common, relevant_splits=relevant_splits(tr.root, tq),
                questions=float(o["questions"].mean()), unavailable=float(o["unavailable"].mean()))
    if "retro_na_path" in models:
        tq = P_("retro_na_path").tau
        Rna = rt(Xtr, fill_new, missing_after_departure=True)
        depth = None if par.maxdepth is None else par.maxdepth * K
        tr_na = SingleTree(par, depth).fit(Rna, ytr)
        o = predict_online_wide(tr_na.root, Xte, tq, time_of_retrospective, fill_new, retrospective=rt)
        add("retro_na_path", o["pred"], o["stage"], splits=tr_na.n_splits(),
            tci=tci(tr_na.root, time_of_retrospective), relevant_splits=relevant_splits(tr_na.root, tq),
            questions=float(o["questions"].mean()), unavailable=float(o["unavailable"].mean()))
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
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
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
    """Repeated stratified k-fold cross-validation over objects.

    The predictions of the ``folds`` test parts are pooled within a repeat, so
    every repeat yields one confusion matrix per policy over all objects.
    Further keyword arguments go to :func:`run_policies`.
    """
    from sklearn.model_selection import StratifiedKFold
    if isinstance(X, StagedData):
        if y is None:
            y = X.y
        X = X.X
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


def choose_tau_for_capacity(X, y, ids, model: str, capacity: float, taus, par: Params = None,
                            folds: int = 5, seed: int = 11, fill_new: float = 1.0, retrospective=None):
    """Threshold of one policy whose alarm workload is closest to ``capacity``.

    The workload is estimated by cross-validation inside ``ids`` (training data
    only).  The TCDT and the filtered cascade are refitted for every threshold,
    because their later trees depend on it.  Returns ``(tau, table of rates)``.
    """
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
                                   seed=seed, return_predictions=True, tau_by_model={model: tau},
                                   retrospective=retrospective)
            flagged += int(pr[model]["pred"].sum())
        rows.append({"model": model, "tau": tau, "cv_alarm_rate": flagged / len(yd)})
    tab = pd.DataFrame(rows)
    j = int(np.argmin(np.abs(tab["cv_alarm_rate"].to_numpy() - capacity) + 1e-9 * np.arange(len(tab))))
    return float(tab["tau"].iloc[j]), tab


def compare_policies(data: StagedData, train_ids, test_ids, models: Sequence[str] = TIME_RESPECTING + ("retro_path", "retro"),
                     par: Union[Params, dict, None] = None, labels: bool = True, **kw) -> pd.DataFrame:
    """Convenience wrapper of :func:`run_policies` for a :class:`StagedData`.

    Returns a compact table (accuracy, sensitivity, timely and ahead sensitivity,
    precision, alarm workload, splits and rules) indexed by policy.
    """
    par = Params.from_any(par)
    res = run_policies(data.X, data.y, train_ids, test_ids, par, models=models, **kw)
    res["alarms"] = (res["tp"] + res["fp"]) / (res["tp"] + res["fp"] + res["tn"] + res["fn"])
    cols = [c for c in ("accuracy", "sensitivity", "timely_sensitivity", "ahead_sensitivity", "precision",
                        "alarms", "splits", "rules") if c in res.columns]
    out = res.set_index("model")[cols]
    out = out.loc[[m for m in models if m in out.index]]
    if labels:
        out.index = [POLICY_LABELS.get(m, m) for m in out.index]
    return out
