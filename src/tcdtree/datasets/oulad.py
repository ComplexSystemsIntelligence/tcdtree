"""Open University Learning Analytics Dataset (OULAD) as staged data.

The OULAD (Kuzilek, Hlosta and Zdrahal 2017, CC BY 4.0) records 32,593
registrations of students in seven distance-learning modules, with their
interactions in the virtual learning environment (VLE) and their assessments.
A registration is an object, decisions are taken 30, 60, 120 and 180 days after
the start of the module, and a registration is at risk as long as the student
has not unregistered.  Registrations withdrawn before the start are excluded.
The event is a final result of withdrawn or fail.

Ten state variables describe activity and assessment up to each decision time;
every one is computed from records dated no later than the decision time:
clicks and active days in total and in the preceding 30 days, clicks before
the start, assessments due and submitted, their share, the mean score and late
submissions.  No demographic variable is used.

The archive (UCI Machine Learning Repository, data set 349) is downloaded once
into the data folder (:func:`tcdtree.datasets.data_home`) and checked against
the SHA-256 of the archive analysed in the paper.
"""
from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from ..data import StagedData
from ._fetch import data_home, fetch

__all__ = ["load_oulad", "OULAD_TIMES", "OULAD_FEATURES", "OULAD_URL", "OULAD_SHA256", "oulad_features"]

OULAD_URL = "https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip"
OULAD_SHA256 = "f2ed1902616c1fe8d2824d872c0b7d2d72be435bf0124d077044fe4be2c6d3e4"
#: Decision times, days from the start of the module.
OULAD_TIMES = (30, 60, 120, 180)
TRAIN_PRESENTATIONS = ("2013B", "2013J", "2014B")
TEST_PRESENTATIONS = ("2014J",)
KEY = ["code_module", "code_presentation", "id_student"]
#: State variables and their readable names.
OULAD_FEATURES = {
    "clicks_total": "VLE clicks to date",
    "clicks_30d": "VLE clicks in the last 30 days",
    "active_days": "active days to date",
    "active_days_30d": "active days in the last 30 days",
    "clicks_pre": "VLE clicks before day 0",
    "assess_due": "assessments due",
    "assess_submitted": "due assessments submitted",
    "share_submitted": "share of due assessments submitted",
    "mean_score": "mean score of submitted assessments",
    "late_submissions": "late submissions",
}
LOG_FEATURES = ("clicks_total", "clicks_30d", "clicks_pre")      # stored as log1p(count)
VARIANTS = {"full": None, "delay7": 7, "delay14": 14, "delay21": 21, "scorefree": "drop"}


# ----------------------------------------------------------------------------
# Raw tables and features (records dated <= t only)
# ----------------------------------------------------------------------------
def _load_raw(path: Path) -> dict:
    """Raw tables; the UCI files code missing values as '?'."""
    z = zipfile.ZipFile(path)
    rd = lambda name, **kw: pd.read_csv(z.open(name), na_values="?", **kw)  # noqa: E731
    return {"info": rd("studentInfo.csv"), "reg": rd("studentRegistration.csv"),
            "ass": rd("assessments.csv"), "sa": rd("studentAssessment.csv"), "courses": rd("courses.csv"),
            "vle": rd("studentVle.csv", dtype={"code_module": "category", "code_presentation": "category",
                                               "id_student": "int32", "id_site": "int32", "date": "int16",
                                               "sum_click": "int32"})}


def _registrations(raw: dict) -> pd.DataFrame:
    r = raw["info"].merge(raw["reg"], on=KEY, how="left", validate="one_to_one")
    r["rid"] = r["code_module"] + "_" + r["code_presentation"] + "_" + r["id_student"].astype(str)
    assert r["rid"].is_unique
    return r


def _prepare_logs(regs, vle, sa, ass):
    k = regs[KEY + ["rid"]].copy()
    for c in KEY[:2]:                                   # same categories as the click log
        k[c] = pd.Categorical(k[c], categories=vle[c].cat.categories)
    k["id_student"] = k["id_student"].astype("int32")
    k["ri"] = np.arange(len(k))
    v = vle.merge(k[KEY + ["ri"]], on=KEY, how="inner")
    daily = v.groupby(["ri", "date"], sort=False)["sum_click"].sum().reset_index()
    daily["rid"] = k["rid"].to_numpy()[daily["ri"].to_numpy()]
    due = ass.dropna(subset=["date"])[["id_assessment", "code_module", "code_presentation", "date"]]
    due = due.rename(columns={"date": "deadline"})      # exams without a date are held at the module end
    subm = sa.merge(due, on="id_assessment", how="inner").merge(regs[KEY + ["rid"]], on=KEY, how="inner")
    return daily[["rid", "date", "sum_click"]], subm[["rid", "deadline", "date_submitted", "score"]], due


def oulad_features(logs, regs: pd.DataFrame, t: int) -> pd.DataFrame:
    """State table at decision time ``t`` (days) for every registration in ``regs``.

    Every filter is of the form ``date <= t``; nothing dated later is read.
    """
    daily, subm, due = logs
    ids = pd.Index(regs["rid"], name="id")
    agg = lambda frame, col, how: frame.groupby("rid")[col].agg(how).reindex(ids).fillna(0.0).astype(float)  # noqa
    d = daily[daily["date"] <= t]
    recent = d[d["date"] > t - 30]                      # the 30 days (t-30, t]
    F = pd.DataFrame(index=ids)
    F["clicks_total"] = np.log1p(agg(d, "sum_click", "sum"))
    F["clicks_30d"] = np.log1p(agg(recent, "sum_click", "sum"))
    F["active_days"] = agg(d, "date", "count")          # one row per registration and day
    F["active_days_30d"] = agg(recent, "date", "count")
    F["clicks_pre"] = np.log1p(agg(d[d["date"] < 0], "sum_click", "sum"))
    n_due = due[due["deadline"] <= t].groupby(["code_module", "code_presentation"]).size()
    mp = pd.MultiIndex.from_frame(regs[["code_module", "code_presentation"]])
    F["assess_due"] = n_due.reindex(mp).fillna(0.0).to_numpy(float)
    s = subm[(subm["deadline"] <= t) & (subm["date_submitted"] <= t)]
    F["assess_submitted"] = agg(s, "deadline", "count")
    F["share_submitted"] = np.where(F["assess_due"] > 0, F["assess_submitted"] / F["assess_due"].replace(0, 1), 0.0)
    F["mean_score"] = s.groupby("rid")["score"].mean().reindex(ids).fillna(0.0).astype(float)
    F["late_submissions"] = agg(s[s["date_submitted"] > s["deadline"]], "deadline", "count")
    assert list(F.columns) == list(OULAD_FEATURES) and not F.isna().any().any()
    return F


def _mean_score_delayed(logs, regs, t, delay):
    """Mean score counted only ``delay`` days after submission (marking dates are not in OULAD)."""
    _, subm, _ = logs
    ids = pd.Index(regs["rid"], name="id")
    s = subm[(subm["deadline"] <= t) & (subm["date_submitted"] <= t) & (subm["date_submitted"] + delay <= t)]
    return s.groupby("rid")["score"].mean().reindex(ids).fillna(0.0).astype(float)


def _build(zpath: Path) -> dict:
    raw = _load_raw(zpath)
    regs_all = _registrations(raw)
    if len(regs_all) != 32593 or len(raw["vle"]) != 10655280:
        raise ValueError("unexpected OULAD tables (registrations or VLE records)")
    u = regs_all["date_unregistration"]
    regs = regs_all[~(u <= 0)].reset_index(drop=True)
    logs = _prepare_logs(regs, raw["vle"], raw["sa"], raw["ass"])
    F_full = [oulad_features(logs, regs, t) for t in OULAD_TIMES]
    feats = {}
    for name, spec in VARIANTS.items():
        if spec is None:
            F = F_full
        elif spec == "drop":
            F = [f.drop(columns=["mean_score"]) for f in F_full]
        else:
            F = []
            for f, t in zip(F_full, OULAD_TIMES):
                g = f.copy()
                g["mean_score"] = _mean_score_delayed(logs, regs, t, spec).to_numpy()
                F.append(g)
        feats[name] = F
    courses = raw["courses"]
    meta = regs.merge(courses, on=["code_module", "code_presentation"], how="left").set_index("rid")
    return {"feats": feats, "meta": meta}


def _cached(zpath: Path, home) -> dict:
    cache = data_home(home) / "oulad_tcdtree_cache.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    c = _build(zpath)
    pd.to_pickle(c, cache)
    return c


def _targets(meta: pd.DataFrame) -> Dict[str, pd.Series]:
    fr = meta["final_result"]
    return {"withdrawn_or_fail": fr.isin(["Withdrawn", "Fail"]).astype(int),
            "withdrawn": (fr == "Withdrawn").astype(int),
            "fail": (fr == "Fail").astype(int)}


def _event_time(meta: pd.DataFrame) -> pd.Series:
    """Unregistration day for a dated withdrawal; module end for fail and undated withdrawal."""
    u, L = meta["date_unregistration"], meta["module_presentation_length"].astype(float)
    wd = meta["final_result"] == "Withdrawn"
    return pd.Series(np.where(wd & u.notna(), u, L), index=meta.index, dtype=float)


def load_oulad(variant: str = "full", endpoint: str = "withdrawn_or_fail", path: Optional[str] = None,
               home: Optional[str] = None, train_presentations: Sequence[str] = TRAIN_PRESENTATIONS,
               test_presentations: Sequence[str] = TEST_PRESENTATIONS) -> StagedData:
    """OULAD as :class:`~tcdtree.StagedData`.

    Parameters
    ----------
    variant : {"full", "scorefree", "delay7", "delay14", "delay21"}
        Information-availability variant of the state tables: all ten variables,
        without the mean score, or with scores counted 7, 14 or 21 days after
        submission.
    endpoint : {"withdrawn_or_fail", "withdrawn", "fail"}
        Warning target.
    path : str, optional
        Local copy of the UCI archive; by default it is downloaded once.
    home : str, optional
        Data folder (default :func:`~tcdtree.datasets.data_home`).

    The temporal hold-out of the paper (training presentations 2013B, 2013J and
    2014B; hold-out 2014J) is returned in ``extras["train_ids"]`` and
    ``extras["test_ids"]``, the retrospective table computed from the raw logs in
    ``extras["wide"]``, the hazard targets (withdrawal in each period) in
    ``y_stage`` and the student of each registration in ``groups``.
    """
    zpath = Path(path) if path is not None else fetch(OULAD_URL, "oulad_uci349.zip", OULAD_SHA256, home)
    c = _cached(zpath, home)
    if variant not in c["feats"]:
        raise ValueError(f"variant must be one of {sorted(c['feats'])}")
    F, meta = c["feats"][variant], c["meta"]
    regs = meta.reset_index()
    u = regs["date_unregistration"]
    X = [F[k].loc[pd.Index(regs.loc[u.isna() | (u > t), "rid"], name="id")] for k, t in enumerate(OULAD_TIMES)]
    ids1 = X[0].index
    W = pd.concat([F[k].loc[ids1].add_suffix(f"@t{k + 1}") for k in range(len(OULAD_TIMES))], axis=1)
    pres = meta.loc[ids1, "code_presentation"]
    train_ids = ids1[pres.isin(train_presentations).to_numpy()]
    test_ids = ids1[pres.isin(test_presentations).to_numpy()]
    y = _targets(meta)[endpoint].loc[ids1]
    unreg = meta["date_unregistration"]
    y_stage = []
    for k, t in enumerate(OULAD_TIMES):
        hi = OULAD_TIMES[k + 1] if k + 1 < len(OULAD_TIMES) else np.inf
        uk = unreg.loc[X[k].index]
        y_stage.append(((uk > t) & (uk <= hi)).astype(int))
    et = _event_time(meta).loc[ids1]
    return StagedData(X, y, y_stage=y_stage, times=list(OULAD_TIMES), event_time=et[y == 1],
                      groups=meta.loc[ids1, "id_student"], names=dict(OULAD_FEATURES), meta=meta.loc[ids1],
                      name="OULAD",
                      description=f"{len(ids1)} registrations at risk at day 30; endpoint {endpoint}; "
                                  f"variant {variant}",
                      extras={"wide": W, "train_ids": train_ids, "test_ids": test_ids, "archive": str(zpath)})
