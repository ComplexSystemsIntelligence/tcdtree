"""Reproduction of the headline results of the paper with the package alone.

``tcdtree reproduce`` (or :func:`reproduce`) recomputes the main comparison
tables on the public data and prints them next to the published values:

* the synthetic key-task process (Table of the synthetic study: 100
  replicates, 1000 training and 3000 test objects),
* the PBC data (warning mode, repeated five-fold cross-validation with median
  imputation inside the folds; hazard mode without splits against the
  Kaplan-Meier estimate),
* the OULAD hold-out presentation 2014J (the archive is downloaded once).

The complete reproduction of the public-data numbers, tables and figures is in
the ``paper/`` folder of the repository.  Results of the random-forest and
logistic cascades may differ in the third decimal between hardware platforms
(scikit-learn's tree building and BLAS are sensitive to floating-point
rounding); every conditional-inference result is reproduced exactly.
"""
from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .ctree import Params
from .data import impute_median
from .metrics import classification_metrics, kaplan_meier, timeliness_metrics

__all__ = ["PAPER", "reproduce_synthetic", "reproduce_pbc", "reproduce_oulad", "reproduce"]

#: Published values (accuracy, sensitivity, timely sensitivity) of the main comparison tables.
PAPER: Dict[str, Dict[str, tuple]] = {
    "synthetic": {"tcdt": (0.685, 0.780, 0.780), "landmark": (0.688, 0.809, 0.809), "filtered": (0.686, 0.789, 0.789),
                  "survtree": (0.689, 0.810, 0.810), "logit": (0.694, 0.762, 0.762), "forest": (0.686, 0.754, 0.754),
                  "stage1": (0.634, 0.513, 0.513), "retro_path": (0.501, 0.076, 0.076), "retro": (0.912, 0.898, 0.076)},
    "pbc": {"tcdt": (0.793, 0.666, 0.666), "landmark": (0.786, 0.723, 0.723), "filtered": (0.804, 0.704, 0.704),
            "survtree": (0.780, 0.782, 0.782), "logit": (0.863, 0.835, 0.835), "forest": (0.851, 0.778, 0.778),
            "stage1": (0.789, 0.537, 0.537), "retro_path": (0.758, 0.481, 0.481), "retro": (0.833, 0.729, 0.193)},
    "oulad": {"tcdt": (0.662, 0.789, 0.789), "landmark": (0.644, 0.818, 0.818), "filtered": (0.682, 0.695, 0.695),
              "survtree": (0.622, 0.864, 0.864), "logit": (0.741, 0.767, 0.767), "forest": (0.712, 0.804, 0.804),
              "stage1": (0.637, 0.458, 0.458), "retro_path": (0.715, 0.415, 0.415), "retro": (0.869, 0.795, 0.415)},
}
MODELS = ("tcdt", "landmark", "filtered", "survtree", "logit", "forest", "stage1", "retro_path", "retro")


def _table(rows: pd.DataFrame, which: str) -> pd.DataFrame:
    from .policies import POLICY_LABELS
    out = []
    for m in MODELS:
        if m not in rows.index:
            continue
        a, s, t = PAPER[which][m]
        out.append({"policy": POLICY_LABELS[m], "accuracy": rows.loc[m, "accuracy"], "paper accuracy": a,
                    "sensitivity": rows.loc[m, "sensitivity"], "paper sensitivity": s,
                    "timely": rows.loc[m, "timely_sensitivity"], "paper timely": t})
    df = pd.DataFrame(out).set_index("policy")
    num = df.columns
    df["match (3 dp)"] = [all(round(r[c], 3) == round(r[f"paper {c}"], 3) for c in ("accuracy", "sensitivity", "timely"))
                          for _, r in df[num].iterrows()]
    return df


def _par_map(fn, args, n_jobs):
    if n_jobs == 1:
        return [fn(*a) for a in args]
    from joblib import Parallel, delayed
    return Parallel(n_jobs=n_jobs)(delayed(fn)(*a) for a in args)


def _key_rep(rep, n=1000, n_test=3000):
    from .datasets.synthetic import simulate
    from .policies import run_policies
    Xa, ya, _, _ = simulate(n=n + n_test, seed=10_000 * n + rep)
    ids = Xa[0].index
    return run_policies(Xa, ya, ids[:n], ids[n:], Params(), models=MODELS, seed=rep)


def reproduce_synthetic(reps: int = 100, n_jobs: int = -1) -> pd.DataFrame:
    """Key-task process: means over replicates against the published table."""
    res = pd.concat(_par_map(_key_rep, [(r,) for r in range(reps)], n_jobs), ignore_index=True)
    return _table(res.groupby("model").mean(numeric_only=True), "synthetic")


def _pbc_repeat(X, y, r, models):
    from sklearn.model_selection import StratifiedKFold

    from .policies import run_policies
    ids = X[0].index
    pooled = {}
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=1 + r).split(ids, y.loc[ids]):
        Xi = impute_median(X, ids[tr])
        _, preds = run_policies(Xi, y, ids[tr], ids[te], Params(), models=models, seed=1 + r, return_predictions=True)
        for m, p in preds.items():
            pooled.setdefault(m, []).append(p)
    from .data import last_stage_of
    last = last_stage_of(X)
    rows = []
    for m, parts in pooled.items():
        p = pd.concat(parts)
        rows.append({"model": m, **classification_metrics(y.loc[p.index], p["pred"]),
                     **timeliness_metrics(y.loc[p.index], p["pred"], p["stage"], last.loc[p.index])})
    return pd.DataFrame(rows)


def reproduce_pbc(repeats: int = 50, n_jobs: int = -1) -> Dict[str, object]:
    """PBC: warning-mode cross-validation and the Kaplan-Meier identity of the hazard mode."""
    from .datasets.pbc import load_pbcseq
    from .tree import TCDT
    d = load_pbcseq()
    w = d.resolved_data()
    res = pd.concat(_par_map(_pbc_repeat, [(w.X, w.y, r, MODELS) for r in range(repeats)], n_jobs), ignore_index=True)
    h = TCDT(mode="hazard", maxdepth=0).fit(d)
    s_tree = np.cumprod(1 - np.array(h.stage_hazards()))
    s_km = kaplan_meier(d.meta["futime"], d.meta["status"] == 2, [365, 730, 1095, 1460])
    return {"warning": _table(res.groupby("model").mean(numeric_only=True), "pbc"),
            "km_identity": pd.DataFrame({"hazard tree without splits": s_tree, "Kaplan-Meier": s_km},
                                        index=["1 year", "2 years", "3 years", "4 years"]),
            "four_year_survival": float(s_tree[-1])}


def reproduce_oulad(path: Optional[str] = None, home: Optional[str] = None) -> pd.DataFrame:
    """OULAD hold-out presentation 2014J against the published table."""
    from .datasets.oulad import load_oulad
    from .policies import run_policies
    d = load_oulad(path=path, home=home)
    par = Params(alpha=0.05, minsplit=200, minbucket=100, maxdepth=2, tau=0.5)
    res = run_policies(d.X, d.y, d.extras["train_ids"], d.extras["test_ids"], par, models=MODELS,
                       retrospective=d.extras["wide"])
    return _table(res.set_index("model"), "oulad")


def reproduce(which=("synthetic", "pbc", "oulad"), reps: int = 100, repeats: int = 50, n_jobs: int = -1,
              oulad_path: Optional[str] = None, verbose: bool = True) -> Dict[str, object]:
    """Run the selected reproductions and print them next to the published values."""
    out = {}
    fmt = {"float_format": "{:.3f}".format}
    for w in which:
        t0 = time.time()
        if w == "synthetic":
            out[w] = reproduce_synthetic(reps, n_jobs)
            tab = out[w]
        elif w == "pbc":
            out[w] = reproduce_pbc(repeats, n_jobs)
            tab = out[w]["warning"]
        elif w == "oulad":
            out[w] = reproduce_oulad(oulad_path)
            tab = out[w]
        else:
            raise ValueError(w)
        if verbose:
            print(f"\n== {w} ({time.time() - t0:.0f} s) ==")
            print(tab.to_string(**fmt))
            if w == "pbc":
                print("\nHazard mode without splits vs Kaplan-Meier (PBC):")
                print(out[w]["km_identity"].to_string(float_format="{:.6f}".format))
    return out
