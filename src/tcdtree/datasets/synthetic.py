"""Synthetic staged processes with known structure (the processes of the paper).

Objects pass through ``K`` periods.  In every period an object still at risk
attempts ``m`` new tasks; task ``j`` of period ``k`` is named ``s<k>_<j>`` and
its state is 1 while it is not completed.  Failure probabilities depend on a
latent ability, so all tasks are correlated, and failed tasks are retaken in
later periods.

* :func:`make_key_task_process` -- after period ``k`` an object leaves with a
  probability that depends only on the first task of that period (the *key
  task*).  The retrospective table of this process carries outcome-dependent
  entries: the tasks of later periods remain open for every object that has
  left.
* :func:`make_path_process` -- process H (the task that drives later
  departures depends on the period-1 cell, so a later rule depends on the
  path) and process P (the same driver on every path).
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd

from ..data import StagedData

__all__ = ["simulate", "simulate_paths", "make_key_task_process", "make_path_process"]


def simulate(n: int = 1000, K: int = 4, m: int = 4, seed: int = 0, gamma: float = 3.0,
             base: Sequence[float] = (-3.0, -3.0, -3.0, -3.0), rho: float = 1.0,
             difficulty: float = -1.2, retake: float = 0.0):
    """Key-task process (tuple output, as in the paper scripts).

    After period ``k`` the object leaves with probability
    ``sigmoid(base[k] + gamma * state of s<k>_1)``.  The target is 1 for objects
    that leave within the ``K`` periods.

    Returns
    -------
    X, y, last_stage, y_stage
        State tables, horizon target, last decision time at risk and the
        departures of every period.
    """
    rng = np.random.default_rng(seed)
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))  # noqa: E731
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


def simulate_paths(n, scenario="H", K=4, m=4, seed=0, g1=1.0, g12=2.5, b1=-3.0, g=5.0, b=-4.5,
                   censor=0.0, shift=None, rho=1.0, difficulty=0.0, d_late=-1.5, retake=0.0, keep_ab=True):
    """Path-dependent processes H and P (tuple output, as in the paper scripts).

    Period 1: the departure after period 1 depends on the first two tasks
    ``A = s1_1`` and ``B = s1_2`` through ``b1 + g1 (A + B) + g12 A B``, so the four
    period-1 cells differ in risk (with the defaults the cell ``(1, 1)`` is
    flagged at ``t_1`` and three cells are deferred).  Period ``k >= 2``: the
    departure depends on one driver task, ``b + g * state(driver)``.  In process
    H the driver depends on the period-1 cell, ``(0,0) -> s<k>_1``,
    ``(1,0) -> s<k>_2``, ``(0,1) -> s<k>_3``, ``(1,1) -> s<k>_4``; in process P it is
    ``s<k>_1`` on every path.  With ``censor > 0`` objects leave without event at
    random after periods ``1..K-1`` (their target is unresolved); ``shift`` is
    added to the latent ability (distribution shift of test objects).

    Returns
    -------
    X, y, last, y_stage, censored, cell
    """
    assert scenario in ("H", "P")
    rng = np.random.default_rng(seed)
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))  # noqa: E731
    ability = rng.normal(size=n) + (0.0 if shift is None else np.asarray(shift, float))
    ids = pd.Index([f"o{i:05d}" for i in range(n)], name="id")
    alive = np.ones(n, bool)
    cens = np.zeros(n, bool)
    state, X, ys = {}, [], []
    last = np.zeros(n, int)
    cell = np.zeros(n, int)
    for k in range(1, K + 1):
        for name in list(state):                               # retakes of open tasks
            if keep_ab and name in ("s1_1", "s1_2"):
                continue                                       # A and B: first-attempt records
            again = alive & (state[name] == 1)
            passed = rng.random(n) < sig(retake + rho * ability)
            state[name] = np.where(again & passed, 0, state[name])
        dk = difficulty if k == 1 else d_late
        for j in range(1, m + 1):                              # new tasks of period k
            fail = rng.random(n) < sig(dk - rho * ability)
            state[f"s{k}_{j}"] = np.where(alive, fail.astype(int), 1)
        last[alive] = k
        X.append(pd.DataFrame({c: v[alive] for c, v in state.items()}, index=ids[alive]).astype(float))
        if k == 1:
            A, B = state["s1_1"].copy(), state["s1_2"].copy()
            cell = A + 2 * B
            z = b1 + g1 * (A + B) + g12 * A * B
        else:
            drv = np.zeros(n, int) if scenario == "P" else cell          # 0-based task index of the driver
            st = np.stack([state[f"s{k}_{j}"] for j in range(1, m + 1)], axis=1)
            z = b + g * st[np.arange(n), drv]
        leave = alive & (rng.random(n) < sig(z))
        ys.append(pd.Series(leave[alive].astype(int), index=ids[alive]))
        alive &= ~leave
        if censor > 0 and k < K:
            c = alive & (rng.random(n) < censor)
            cens |= c
            alive &= ~c
    y = pd.Series(((~alive) & (~cens)).astype(int), index=ids)
    return X, y, pd.Series(last, index=ids), ys, pd.Series(cens, index=ids), pd.Series(cell, index=ids)


def _task_names(X):
    names = {}
    for x in X:
        for c in x.columns:
            k, j = c[1:].split("_")
            names[c] = f"task {j} of period {k} open"
    return names


def make_key_task_process(n: int = 1000, K: int = 4, m: int = 4, seed: int = 0, gamma: float = 3.0,
                          **kw) -> StagedData:
    """Key-task process as :class:`~tcdtree.StagedData` (see :func:`simulate`).

    The departures of every period are stored in ``y_stage`` (hazard-mode targets).
    """
    X, y, last, y_stage = simulate(n=n, K=K, m=m, seed=seed, gamma=gamma, **kw)
    return StagedData(X, y, y_stage=y_stage, times=list(range(1, K + 1)), names=_task_names(X),
                      name="key-task process",
                      description=f"{n} objects, {K} periods, {m} new tasks per period; departure after period k "
                                  f"driven by task 1 of period k (odds x e^{gamma:g} if open)")


def make_path_process(n: int = 1000, scenario: str = "H", K: int = 4, seed: int = 0, **kw) -> StagedData:
    """Path-dependent process H or P as :class:`~tcdtree.StagedData` (see :func:`simulate_paths`).

    Objects that left at random without the event are kept in the state tables
    but have no resolved target (they are absent from ``y``); the period-1 cell
    is stored in ``meta``.
    """
    X, y, last, ys, cens, cell = simulate_paths(n, scenario=scenario, K=K, seed=seed, **kw)
    resolved = cens.index[~cens.to_numpy()]
    meta = pd.DataFrame({"cell": cell, "censored": cens})
    return StagedData(X, y.loc[resolved], y_stage=ys, times=list(range(1, K + 1)), names=_task_names(X),
                      meta=meta, name=f"process {scenario}",
                      description="later driver depends on the period-1 cell" if scenario == "H"
                      else "the same later driver on every path")
