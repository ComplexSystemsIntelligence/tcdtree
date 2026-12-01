"""synth_gen.py -- generator of the path-dependent scenarios H and P (round-3 synthetic study).

simulate_paths(n, scenario, ...) follows tcdt.simulate (latent ability, m new tasks per period, state 1 while a
task is not completed, failed tasks retaken in later periods) with two changes:

Period 1.  The departure after period 1 depends on the first two tasks A = s1_1 and B = s1_2:
           logit = b1 + g1 * (A + B) + g12 * A * B.
           The four period-1 cells (A, B) therefore differ in risk; with the default parameters the cell
           (1, 1) is flagged at t1 and the cells (0, 0), (1, 0), (0, 1) are deferred (three defer cells).
Period k >= 2.  The departure after period k depends on one driver task of period k:
           logit = b + g * state(driver).
           Scenario H ('history-dependent later effect'): the driver depends on the period-1 cell,
              (0,0) -> s<k>_1, (1,0) -> s<k>_2, (0,1) -> s<k>_3, (1,1) -> s<k>_4.
              A separate subtree per defer cell needs one split; a pooled tree per decision time must first
              identify the cell (two splits) and then test the driver (a third split), which a tree with two split
              levels per decision time cannot do.
           Scenario P ('shared later effect'): the driver is s<k>_1 for every object, so all defer cells share the
              later rule and a pooled tree uses all deferred objects to estimate it.
Records.   With keep_ab=True (default) A and B are first-attempt results that keep their t1 value at every later
           decision time, so a pooled tree can identify the period-1 cell from x(t_k); other failed tasks are retaken.
Random exit.  After periods 1..K-1 an object still present leaves without event with probability `censor`
           (non-informative); its warning target is unresolved (returned in `cens`).
Shift.     `shift` (array of length n) is added to the latent ability (distribution shift of the test objects).
Returns X (list of stage tables), y (event within the K periods; 0 for unresolved objects, which callers exclude),
last (last decision time at risk), y_stage, cens (bool Series), cell (period-1 cell 0..3 = A + 2B).
"""
import numpy as np
import pandas as pd


def simulate_paths(n, scenario="H", K=4, m=4, seed=0, g1=1.0, g12=2.5, b1=-3.0, g=5.0, b=-4.5,
                   censor=0.0, shift=None, rho=1.0, difficulty=0.0, d_late=-1.5, retake=0.0, keep_ab=True):
    assert scenario in ("H", "P")
    rng = np.random.default_rng(seed)
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))
    ability = rng.normal(size=n) + (0.0 if shift is None else np.asarray(shift, float))
    ids = pd.Index([f"o{i:05d}" for i in range(n)], name="id")
    alive = np.ones(n, bool); cens = np.zeros(n, bool)
    state, X, ys = {}, [], []
    last = np.zeros(n, int); cell = np.zeros(n, int)
    for k in range(1, K + 1):
        for name in list(state):                               # retakes of open tasks
            if keep_ab and name in ("s1_1", "s1_2"):
                continue                                       # A and B: first-attempt records, never overwritten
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
            cens |= c; alive &= ~c
    y = pd.Series(((~alive) & (~cens)).astype(int), index=ids)
    return X, y, pd.Series(last, index=ids), ys, pd.Series(cens, index=ids), pd.Series(cell, index=ids)
