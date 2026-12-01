"""Primary biliary cirrhosis: the sequential Mayo Clinic data (``pbcseq``).

312 patients of the Mayo Clinic trial in primary biliary cirrhosis with 1945
visits (Murtaugh et al. 1994; distributed with the R package ``survival`` of
Therneau and Grambsch).  Decisions are taken at enrolment and after one, two
and three years on the patients still under follow-up.  The state variables are
age and the last recorded values of eleven clinical and laboratory variables,
with bilirubin, alkaline phosphatase and aspartate aminotransferase on a
logarithmic scale; cholesterol is left out because it is missing at 42% of the
visits.  Remaining gaps are left missing here; the paper fills them with the
medians of the training folds (:func:`tcdtree.data.impute_median`).

A copy of the table is bundled with the package (``pbcseq.csv.gz``) and is
checked against the SHA-256 fingerprint of the table analysed in the paper.
"""
from __future__ import annotations

import hashlib
import io
from importlib import resources
from typing import Optional

import numpy as np
import pandas as pd

from ..data import StagedData

__all__ = ["load_pbcseq_table", "load_pbcseq", "PBC_TIMES", "PBC_FEATURES", "PBC_LABELS"]

URL = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/survival/pbcseq.csv"
DATA_SHA256 = "bda29f881cffe1af151ef58998ea246518ed45806f30be5b64c214d698f3806d"
#: Decision times in days since enrolment.
PBC_TIMES = (0, 365, 730, 1095)
PBC_END = 1460                                   # end of the last hazard period
RAW_TV = ["ascites", "hepato", "spiders", "edema", "bili", "chol", "albumin", "alk.phos",
          "ast", "platelet", "protime", "stage"]
#: State variables of the paper.
PBC_FEATURES = ["age", "ascites", "hepato", "spiders", "edema", "log_bili", "albumin", "log_alkphos",
                "log_ast", "platelet", "protime", "histo_stage"]
PBC_LABELS = {"age": "age (years)", "ascites": "ascites", "hepato": "hepatomegaly", "spiders": "spider angiomata",
              "edema": "edema score", "log_bili": "ln bilirubin (mg/dl)", "albumin": "albumin (g/dl)",
              "log_alkphos": "ln alkaline phosphatase (U/l)", "log_ast": "ln AST (U/ml)",
              "platelet": "platelets (1000/ml)", "protime": "prothrombin time (s)",
              "histo_stage": "histologic stage", "log_chol": "ln cholesterol (mg/dl)"}


def _fingerprint(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.to_csv(index=False, float_format="%.10g", lineterminator="\n").encode()).hexdigest()


def load_pbcseq_table(path: Optional[str] = None, download: bool = False) -> pd.DataFrame:
    """The raw visit table (1945 visits of 312 patients), verified by its fingerprint.

    By default the bundled copy is used; ``path`` reads a local CSV and
    ``download=True`` fetches the public Rdatasets copy.
    """
    if path is not None:
        df = pd.read_csv(path)
    elif download:
        import urllib.request
        df = pd.read_csv(io.BytesIO(urllib.request.urlopen(URL, timeout=120).read()))
    else:
        with resources.files("tcdtree.datasets.data").joinpath("pbcseq.csv.gz").open("rb") as fh:
            df = pd.read_csv(fh, compression="gzip")
    df = df.drop(columns=[c for c in ("rownames", "Unnamed: 0") if c in df.columns])
    if df.shape != (1945, 19) or df["id"].nunique() != 312:
        raise ValueError(f"unexpected pbcseq table of shape {df.shape}")
    if _fingerprint(df) != DATA_SHA256:
        raise ValueError("the pbcseq table differs from the one analysed in the paper")
    return df


def _baseline(df):
    return df.groupby("id")[["futime", "status", "age", "trt", "sex"]].first()


def _stage_tables(df, features=PBC_FEATURES, times=PBC_TIMES, risk_set_only=True):
    b = _baseline(df)
    X = []
    for t in times:
        v = df[df["day"] <= t].sort_values(["id", "day"])
        last = v.groupby("id")[RAW_TV].last()        # GroupBy.last skips missing values
        x = pd.DataFrame(index=b.index)
        x["age"] = b["age"]
        for c in ("ascites", "hepato", "spiders", "edema", "albumin", "platelet", "protime"):
            x[c] = last[c]
        x["log_bili"] = np.log(last["bili"])
        x["log_alkphos"] = np.log(last["alk.phos"])
        x["log_ast"] = np.log(last["ast"])
        x["log_chol"] = np.log(last["chol"])
        x["histo_stage"] = last["stage"]
        x = x[list(features)].astype(float)
        X.append(x[b["futime"] > t] if risk_set_only else x)
    return X


def load_pbcseq(horizon_days: int = 1826, composite: bool = False, features=PBC_FEATURES,
                path: Optional[str] = None, download: bool = False) -> StagedData:
    """PBC sequential data as :class:`~tcdtree.StagedData`.

    Parameters
    ----------
    horizon_days : int
        Warning target: death within this many days of enrolment (five years by
        default).  Patients censored or transplanted earlier have no resolved
        label and are absent from ``y`` (they remain in the state tables and in
        the hazard targets).
    composite : bool
        Count transplantation as an event (composite endpoint) instead of
        censoring it.
    features : list of str
        State variables (``log_chol`` may be added).

    The hazard targets cover the four yearly periods up to 1460 days:
    ``y_stage[k]`` is the event in ``(t_k, t_{k+1}]``, ``time[k]`` the time from
    ``t_k`` to the event, to censoring or the period length.
    """
    df = load_pbcseq_table(path, download)
    b = _baseline(df)
    X = _stage_tables(df, features)
    codes = [1, 2] if composite else [2]
    ev = b["status"].isin(codes) & (b["futime"] <= horizon_days)
    resolved = ev | (b["futime"] > horizon_days)
    y = ev[resolved].astype(int)
    bounds = list(PBC_TIMES) + [PBC_END]
    Y, TT = [], []
    for k in range(len(PBC_TIMES)):
        lo, hi = bounds[k], bounds[k + 1]
        ids = X[k].index
        fu, st = b.loc[ids, "futime"], b.loc[ids, "status"]
        inside = fu <= hi
        Y.append((inside & st.isin(codes)).astype(int))
        TT.append((np.minimum(fu, hi) - lo).astype(float))
    event_time = b.loc[b["status"].isin(codes), "futime"].astype(float)
    names = {f: PBC_LABELS.get(f, f) for f in features}
    endpoint = "death or transplantation" if composite else "death"
    return StagedData(X, y, y_stage=Y, time=TT, interval_length=[365.0] * len(PBC_TIMES), times=list(PBC_TIMES),
                      event_time=event_time, names=names, meta=b, name="PBC (pbcseq)",
                      description=f"312 patients, decisions at enrolment and after 1, 2 and 3 years; "
                                  f"warning target {endpoint} within {horizon_days} days")
