"""Hazard mode: discrete-time survival on shrinking risk sets.

In hazard mode no cell of the staged tree is final: the subtree of stage
``k + 1`` is grown below every cell of stage ``k`` on its members still at risk,
splits use log-rank scores and every cell carries the Kaplan-Meier hazard of
its period.  Without splits the product of one minus the stage hazards
reproduces the Kaplan-Meier estimate of the whole cohort at the decision times,
also when objects are censored inside periods.

:func:`hazard_predictions` predicts the one-period hazard of every test object
at risk at every decision time with four models: the TCDT in hazard mode, the
life table (the same tree without splits), a person-period survival tree with
the period as a covariate, and a logistic regression per period.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .ctree import Params
from .data import _stage_rows
from .metrics import concordance_index, interval_brier
from .tree import TCDT, SingleTree

__all__ = ["hazard_predictions", "score_hazards", "life_table"]


def hazard_predictions(Xtr, ytr_stage, Xte, par: Params = None, time_tr=None, interval_length=None,
                       models=("tcdt_hazard", "km", "pp_tree", "logit_hazard"), fill_new: float = 1.0,
                       pp_depth: Optional[int] = None) -> Dict[str, List[pd.Series]]:
    """One-period hazards ``h(t_k | state at t_k)`` of the test objects.

    Parameters
    ----------
    Xtr, Xte : list of DataFrame
        State tables of the training and test objects.
    ytr_stage : list of Series
        Event in the period that follows ``t_k`` (training objects at risk at ``t_k``).
    par : Params
        Tree parameters.
    time_tr, interval_length : optional
        Times inside the periods for the censoring-aware fit (see :class:`~tcdtree.TCDT`).
    models : sequence of str
        ``tcdt_hazard`` (TCDT in hazard mode), ``km`` (no split, the life table),
        ``pp_tree`` (person-period tree with the period as a covariate) and
        ``logit_hazard`` (one logistic regression per period).  Periods with
        censoring inside them are left out of the ``pp_tree`` and ``logit_hazard``
        training records.

    Returns
    -------
    dict
        Model name -> list of Series, one per stage, indexed by the test objects
        at risk; the fitted trees are returned under ``_tree`` and ``_pp_tree``.
    """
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
        cols: List[str] = []
        for x in Xtr:
            cols += [c for c in x.columns if c not in cols]
        cols += ["period"]
        rows, tgt = [], []
        for k in range(K):
            z = _stage_rows(Xtr[k].loc[keep[k]], k + 1, cols, fill_new)
            z.index = [f"{i}|{k + 1}" for i in keep[k]]
            rows.append(z)
            tgt.append(pd.Series(ytr_stage[k].loc[keep[k]].to_numpy(), index=z.index))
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
                res.append(pd.Series(float(yk.mean()), index=Xte[k].index))
                continue
            m = LogisticRegression(C=1.0, max_iter=2000).fit(xk.fillna(0.0).to_numpy(), yk.to_numpy())
            res.append(pd.Series(m.predict_proba(Xte[k].fillna(0.0).to_numpy())[:, 1], index=Xte[k].index))
        out["logit_hazard"] = res
    return out


def score_hazards(pred: Dict[str, List[pd.Series]], yte_stage, time_te=None, interval_length=None) -> pd.DataFrame:
    """Score one-period hazard predictions period by period.

    Returns one row per model and period with the interval Brier score (IPCW when
    ``time_te`` is given), the concordance index and the mean predicted and
    observed hazard; the skill relative to ``km`` is added when it is present.
    """
    rows = []
    for name, H in pred.items():
        if name.startswith("_"):
            continue
        for k, h in enumerate(H):
            ids = h.index
            e = yte_stage[k].loc[ids].to_numpy(int)
            if time_te is not None:
                t = time_te[k].loc[ids].to_numpy(float)
                d = interval_length[k]
            else:
                t, d = np.ones(len(ids)), 1.0
            rows.append({"model": name, "period": k + 1, "n": len(ids),
                         "brier": interval_brier(1.0 - h.to_numpy(float), e == 1, t, d),
                         "concordance": concordance_index(h.to_numpy(float), e == 1, t),
                         "mean_predicted_hazard": float(h.mean()), "observed_rate": float(e.mean())})
    out = pd.DataFrame(rows)
    if "km" in pred:
        ref = out[out.model == "km"].set_index("period")["brier"]
        out["skill"] = 1.0 - out["brier"] / out["period"].map(ref)
    return out


def life_table(X, y_stage) -> pd.DataFrame:
    """At risk, events, hazard and survival at every decision time (no censoring inside periods)."""
    rows, s = [], 1.0
    for k, (x, e) in enumerate(zip(X, y_stage), start=1):
        n, d = len(x), int(e.loc[x.index].sum())
        h = d / n if n else float("nan")
        s *= 1.0 - h
        rows.append({"period": k, "at_risk": n, "events": d, "hazard": h, "survival": s})
    return pd.DataFrame(rows).set_index("period")
