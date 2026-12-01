"""Staged data: state tables at the decision times of a shrinking risk set.

Objects are followed over decision times ``t_1 < ... < t_K``.  The *risk set*
at ``t_k`` collects the objects that can still be acted upon; it shrinks as
objects leave.  For every object at risk at ``t_k`` a *state vector* summarises
what is known about it at that time.  A :class:`StagedData` holds the list of
state tables ``X[k-1]`` (one row per object at risk at ``t_k``, indexed by the
object id) together with the targets and, optionally, the calendar of the
decision times, event times and cluster labels.

The module also contains the tables that the reference policies need: the
retrospective table (every variable at every decision time, as a classifier
fitted in retrospect would be given it), person-period records and the
discrete-time events implied by a horizon target.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "StagedData", "subset", "last_stage_of", "retrospective_table", "time_of_retrospective",
    "stage_events", "person_period", "landmark_person_period", "impute_median",
]


# ----------------------------------------------------------------------------
# Functions on lists of state tables (the representation used throughout)
# ----------------------------------------------------------------------------
def subset(X: Sequence[pd.DataFrame], ids) -> List[pd.DataFrame]:
    """State tables restricted to the objects in ``ids``."""
    ids = pd.Index(ids)
    return [x.loc[x.index.intersection(ids)] for x in X]


def last_stage_of(X: Sequence[pd.DataFrame]) -> pd.Series:
    """Last decision time (1-based) at which each object is in the risk set."""
    last = pd.Series(0, index=X[0].index)
    for k, x in enumerate(X, start=1):
        last.loc[x.index] = k
    return last


def retrospective_table(X: Sequence[pd.DataFrame], fill_new: float = 1.0,
                        missing_after_departure: bool = False) -> pd.DataFrame:
    """One wide table with every variable at every decision time.

    Columns are named ``'<variable>@t<k>'``.  For an object that has left the
    risk set a variable keeps its last recorded value, and a variable that
    first appears later takes ``fill_new`` (for example 1 = 'not completed').
    Such a table can only be assembled after ``t_K``; it is the input of a
    classifier fitted in retrospect, and its filled entries carry information
    about the departure itself.  With ``missing_after_departure=True`` the
    entries after an object's departure are left missing instead.
    """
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


def time_of_retrospective(node) -> int:
    """Decision time of the variable tested by a split of a retrospective tree."""
    return int(node.feature.rsplit("@t", 1)[1])


def stage_events(X: Sequence[pd.DataFrame], y: pd.Series) -> List[pd.Series]:
    """Discrete-time targets implied by a horizon target.

    An object with an event (``y = 1``) whose last decision time is ``L`` has its
    event in period ``L`` (between ``t_L`` and ``t_{L+1}``); its earlier periods
    are event-free.  Objects without event contribute zeros.
    """
    last = last_stage_of(X)
    out = []
    for k, x in enumerate(X, start=1):
        ids = x.index
        out.append(((y.loc[ids] == 1) & (last.loc[ids] == k)).astype(int))
    return out


def impute_median(X: Sequence[pd.DataFrame], train_ids) -> List[pd.DataFrame]:
    """Fill the gaps of every state table with the medians of the training objects."""
    train_ids = pd.Index(train_ids)
    return [x.fillna(x.loc[x.index.intersection(train_ids)].median()) for x in X]


def _stage_rows(x: pd.DataFrame, k: int, columns, fill_new: float) -> pd.DataFrame:
    z = x.reindex(columns=[c for c in columns if c != "period"])
    new = [c for c in z.columns if c not in x.columns]
    if new:
        z[new] = fill_new                              # variables that appear only later
    z["period"] = float(k)
    return z


def person_period(X: Sequence[pd.DataFrame], y: pd.Series, fill_new: float = 1.0):
    """Stacked person-period table and its event target.

    One row per object and decision time at risk, with the period index as a
    covariate; the target is 1 in the period of the event.
    """
    cols: List[str] = []
    for x in X:
        cols += [c for c in x.columns if c not in cols]
    cols = cols + ["period"]
    ev = stage_events(X, y)
    rows, tgt = [], []
    for k, (x, e) in enumerate(zip(X, ev), start=1):
        z = _stage_rows(x, k, cols, fill_new)
        z.index = [f"{i}|{k}" for i in x.index]
        rows.append(z)
        tgt.append(pd.Series(e.to_numpy(), index=z.index))
    return pd.concat(rows)[cols], pd.concat(tgt)


def landmark_person_period(xk: pd.DataFrame, y: pd.Series, last: pd.Series, k: int, K: int):
    """Person-period records of the objects at risk at ``t_k`` for the periods
    ``j = k..L_i``, with the state known at ``t_k`` and the period ``j`` as
    covariates; the target is 1 in the period of the event."""
    rows, tgt = [], []
    for j in range(k, K + 1):
        ids = xk.index[(last.loc[xk.index] >= j).to_numpy()]
        z = xk.loc[ids].copy()
        z["period"] = float(j)
        z.index = [f"{i}|{j}" for i in ids]
        rows.append(z)
        tgt.append(pd.Series(((y.loc[ids] == 1) & (last.loc[ids] == j)).astype(int).to_numpy(), index=z.index))
    return pd.concat(rows), pd.concat(tgt)


# ----------------------------------------------------------------------------
# The container
# ----------------------------------------------------------------------------
@dataclass
class StagedData:
    """State tables of a shrinking risk set and their targets.

    Parameters
    ----------
    X : list of DataFrame
        ``X[k-1]`` holds the state vectors known at ``t_k``, one row per object at
        risk at ``t_k`` (index = object id).  Risk sets must be nested.
    y : Series, optional
        Warning-mode target, 1 if the event occurs within the horizon.  Objects
        whose label is not resolved may be left out.
    y_stage : list of Series, optional
        Hazard-mode targets, one per decision time: 1 if the event occurs in the
        period that follows ``t_k`` (indexed like ``X[k-1]``).
    time : list of Series, optional
        Hazard mode with censoring inside the periods: time from ``t_k`` to the
        event or to censoring, or the period length for objects still present at
        ``t_{k+1}``.
    interval_length : list of float, optional
        Period lengths ``t_{k+1} - t_k`` (required with ``time``).
    times : sequence of float, optional
        Calendar of the decision times (for example days since entry).
    event_time : Series, optional
        Calendar time of the event of the objects with ``y = 1`` (for lead times).
    groups : Series, optional
        Cluster label of every object (for clustered bootstrap or grouped CV).
    names : dict, optional
        Readable names of the variables.
    meta : DataFrame, optional
        Any further per-object information (cohort, presentation, ...).
    name, description : str
        Free text.
    extras : dict
        Data-set specific companions (for example a retrospective table computed
        from raw logs, or a predefined train/test split).
    """

    X: List[pd.DataFrame]
    y: Optional[pd.Series] = None
    y_stage: Optional[List[pd.Series]] = None
    time: Optional[List[pd.Series]] = None
    interval_length: Optional[List[float]] = None
    times: Optional[Sequence[float]] = None
    event_time: Optional[pd.Series] = None
    groups: Optional[pd.Series] = None
    names: Dict[str, str] = field(default_factory=dict)
    meta: Optional[pd.DataFrame] = None
    name: str = ""
    description: str = ""
    extras: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self):
        self.X = [x if isinstance(x, pd.DataFrame) else pd.DataFrame(x) for x in self.X]
        if not self.X:
            raise ValueError("at least one state table is required")
        for k in range(1, len(self.X)):
            extra = self.X[k].index.difference(self.X[k - 1].index)
            if len(extra):
                raise ValueError(f"risk sets must be nested: {len(extra)} objects of t{k + 1} are not at risk at t{k}")
        if self.times is not None and len(self.times) != len(self.X):
            raise ValueError("times must have one entry per decision time")

    # -- shape --------------------------------------------------------------
    @property
    def K(self) -> int:
        """Number of decision times."""
        return len(self.X)

    @property
    def ids(self) -> pd.Index:
        """Objects at risk at the first decision time."""
        return self.X[0].index

    @property
    def n(self) -> int:
        return len(self.ids)

    @property
    def risk_sets(self) -> List[pd.Index]:
        return [x.index for x in self.X]

    @property
    def last_stage(self) -> pd.Series:
        """Last decision time at which each object is at risk."""
        return last_stage_of(self.X)

    @property
    def features(self) -> List[List[str]]:
        return [list(x.columns) for x in self.X]

    @property
    def resolved(self) -> pd.Index:
        """Objects with a resolved warning target."""
        if self.y is None:
            raise ValueError("no warning target")
        return self.ids.intersection(self.y.index)

    def __repr__(self) -> str:
        sizes = "/".join(str(len(x)) for x in self.X)
        tgt = []
        if self.y is not None:
            yy = self.y.reindex(self.ids).dropna()
            tgt.append(f"y: {int(yy.sum())} events of {len(yy)}")
        if self.y_stage is not None:
            tgt.append("hazard targets")
        label = f"{self.name}: " if self.name else ""
        return f"<StagedData {label}K={self.K}, at risk {sizes}" + (", " + ", ".join(tgt) if tgt else "") + ">"

    # -- selections ---------------------------------------------------------
    def subset(self, ids) -> StagedData:
        """The same data restricted to the objects in ``ids``."""
        ids = pd.Index(ids)
        keep = self.ids.intersection(ids)
        sel = lambda s: None if s is None else s.loc[s.index.intersection(keep)]
        sel_list = lambda L: None if L is None else [s.loc[s.index.intersection(keep)] for s in L]
        return replace(self, X=subset(self.X, keep), y=sel(self.y), y_stage=sel_list(self.y_stage),
                       time=sel_list(self.time), event_time=sel(self.event_time), groups=sel(self.groups),
                       meta=None if self.meta is None else self.meta.loc[self.meta.index.intersection(keep)])

    def resolved_data(self) -> StagedData:
        """The objects with a resolved warning target."""
        return self.subset(self.resolved)

    def train_test_split(self, test_size: float = 0.3, seed: int = 0, stratify: bool = True,
                         by_group: bool = False):
        """Random split of the resolved objects (by cluster with ``by_group``).

        Returns ``(train_ids, test_ids)``.  For data with a calendar a temporal
        hold-out is preferable; see the evaluation protocol.
        """
        rng = np.random.default_rng(seed)
        ids = self.resolved if self.y is not None else self.ids
        if by_group:
            if self.groups is None:
                raise ValueError("by_group needs groups")
            g = self.groups.loc[ids]
            ug = np.array(sorted(g.unique()), dtype=object)
            rng.shuffle(ug)
            test_g = set(ug[: int(round(test_size * len(ug)))])
            test = ids[g.isin(test_g).to_numpy()]
        elif stratify and self.y is not None:
            test = []
            yy = self.y.loc[ids]
            for v in (0, 1):
                part = np.array(ids[(yy == v).to_numpy()], dtype=object)
                rng.shuffle(part)
                test += list(part[: int(round(test_size * len(part)))])
            test = pd.Index(test)
        else:
            perm = np.array(ids, dtype=object)
            rng.shuffle(perm)
            test = pd.Index(perm[: int(round(test_size * len(perm)))])
        return ids.difference(test, sort=False), ids.intersection(test, sort=False)

    # -- derived tables -----------------------------------------------------
    def retrospective_table(self, fill_new: float = 1.0, missing_after_departure: bool = False) -> pd.DataFrame:
        return retrospective_table(self.X, fill_new, missing_after_departure)

    def person_period(self, fill_new: float = 1.0):
        return person_period(self.X, self._y_required(), fill_new)

    def stage_events(self) -> List[pd.Series]:
        """Hazard targets implied by the warning target (events at the last stage at risk)."""
        return stage_events(self.X, self._y_required())

    def _y_required(self) -> pd.Series:
        if self.y is None:
            raise ValueError("this operation needs the warning target y")
        return self.y

    def summary(self) -> pd.DataFrame:
        """Risk sets, events and departures at every decision time."""
        rows = []
        last = self.last_stage
        for k, x in enumerate(self.X, start=1):
            r = {"decision time": f"t{k}" if self.times is None else self.times[k - 1],
                 "at risk": len(x), "variables": x.shape[1]}
            if self.y is not None:
                yy = self.y.reindex(x.index)
                r["events among at risk"] = int((yy == 1).sum())
                r["unresolved"] = int(yy.isna().sum())
            nxt = self.X[k].index if k < self.K else pd.Index([])
            r["leave after t_k"] = int(len(x.index.difference(nxt))) if k < self.K else int((last == k).sum())
            if self.y_stage is not None:
                r["events in period"] = int(self.y_stage[k - 1].sum())
            rows.append(r)
        return pd.DataFrame(rows).set_index("decision time")

    # -- constructors -------------------------------------------------------
    @classmethod
    def from_tables(cls, X: Sequence[pd.DataFrame], y: Optional[pd.Series] = None, **kw) -> StagedData:
        """From a list of state tables (the native representation)."""
        return cls(list(X), y, **kw)

    @classmethod
    def from_wide(cls, df: pd.DataFrame, stage_of: Mapping[str, int], last_stage, y=None,
                  **kw) -> StagedData:
        """From one row per object.

        Parameters
        ----------
        df : DataFrame
            One row per object (index = object id).
        stage_of : mapping
            Column -> decision time (1-based) at which the column becomes known.
            A column known at ``t_j`` is part of every state table ``k >= j``
            (with the same value; use :meth:`from_event_log` for variables whose
            value changes).
        last_stage : Series or str
            Last decision time at which each object is at risk (or the name of
            the column that holds it).
        y : Series or str, optional
            Warning target (or the name of its column).
        """
        last = df[last_stage] if isinstance(last_stage, str) else pd.Series(last_stage).reindex(df.index)
        if isinstance(y, str):
            y = df[y]
        K = int(max(stage_of.values()))
        X = []
        for k in range(1, K + 1):
            cols = [c for c, s in stage_of.items() if s <= k]
            X.append(df.loc[(last >= k).to_numpy(), cols].astype(float))
        return cls(X, None if y is None else pd.Series(y).loc[df.index], **kw)

    @classmethod
    def from_event_log(cls, log: pd.DataFrame, exits: pd.DataFrame, decision_times: Sequence[float], *,
                       id_col: str = "id", time_col: str = "time", variable_col: str = "variable",
                       value_col: str = "value", exit_time_col: str = "exit_time", event_col: str = "event",
                       horizon: Optional[float] = None, end: Optional[float] = None,
                       schedule: Optional[Mapping[int, Sequence[str]]] = None,
                       fill: Optional[Mapping[str, float]] = None, **kw) -> StagedData:
        """Build state tables from an event log.

        The state of variable ``v`` of object ``i`` at ``t_k`` is the value of its
        last record with ``time <= t_k`` (for a quantity recorded with a delay, use
        the time at which it became available).  An object is at risk at ``t_k``
        if it has not left by then (exit time missing or later than ``t_k``).

        Parameters
        ----------
        log : DataFrame
            Long table with columns id, time, variable, value.
        exits : DataFrame
            One row per object with columns id, exit time (missing if still under
            observation) and event (1 if the exit is the event of interest).
        decision_times : sequence of float
            ``t_1 < ... < t_K`` on the time scale of the log.
        horizon : float, optional
            Warning target: event with exit time ``<= horizon``.  Objects that left
            without the event before the horizon are unresolved and left out of
            ``y``.  Default: no limit (every observed event counts and objects
            without exit are event-free).
        end : float, optional
            End of the last period for the hazard targets (default ``horizon``, or
            ``t_K`` plus the last period length).
        schedule : mapping, optional
            Decision time (1-based) -> variables that enter ``X[k-1]``.  By default
            a variable enters at the first decision time by which it has a record.
        fill : mapping, optional
            Value of a variable for an object at risk without a record so far
            (otherwise missing, which the trees route to the larger child).
        """
        t = np.asarray(decision_times, float)
        if np.any(np.diff(t) <= 0):
            raise ValueError("decision times must increase")
        K = len(t)
        ex = exits.set_index(id_col)
        ids = pd.Index(ex.index, name="id")
        et = pd.to_numeric(ex[exit_time_col], errors="coerce")
        ev = ex[event_col].fillna(0).astype(int)
        lg = log[[id_col, time_col, variable_col, value_col]].copy()
        lg = lg[lg[id_col].isin(ids)].sort_values([id_col, time_col], kind="mergesort")
        variables: List[str] = []
        X = []
        for k, tk in enumerate(t, start=1):
            at_risk = ids[(et.isna() | (et > tk)).to_numpy()]
            known = lg[lg[time_col] <= tk]
            last = known.groupby([id_col, variable_col], sort=False)[value_col].last().unstack()
            if schedule is not None:
                cols = list(schedule.get(k, []))
                cols = [c for c in variables if c not in cols] + cols if k > 1 else cols
            else:
                cols = variables + [c for c in last.columns if c not in variables]
            variables = cols
            xk = last.reindex(index=at_risk, columns=cols).astype(float)
            if fill:
                for c, v in fill.items():
                    if c in xk.columns:
                        xk[c] = xk[c].fillna(v)
            xk.index.name = "id"
            X.append(xk)
        if horizon is None:
            y = (ev == 1).astype(int)
        else:
            happened = (ev == 1) & (et <= horizon)
            resolved = happened | et.isna() | (et > horizon)
            y = happened[resolved].astype(int)
        stop = end if end is not None else (horizon if horizon is not None else t[-1] + (t[-1] - t[-2] if K > 1 else 1.0))
        bounds = list(t) + [stop]
        y_stage, time_, lengths = [], [], []
        for k in range(K):
            r = X[k].index
            lo, hi = bounds[k], bounds[k + 1]
            e_k = et.loc[r]
            evk = ((ev.loc[r] == 1) & (e_k > lo) & (e_k <= hi)).astype(int)
            tk = np.minimum(e_k.fillna(np.inf), hi) - lo
            y_stage.append(evk)
            time_.append(pd.Series(tk.to_numpy(float), index=r))
            lengths.append(float(hi - lo))
        event_time = et[(ev == 1)]
        return cls(X, y, y_stage=y_stage, time=time_, interval_length=lengths, times=list(t),
                   event_time=event_time, **kw)
