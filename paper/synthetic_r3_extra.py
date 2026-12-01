"""Extra H/P cells requested in review: (a) cascades with three split levels per stage (complexity-matched
comparison; TCDT kept at two), (b) weaker later driver g = 3. K = 4, 50% events, n_train = 1000, 100 replicates,
same seeds as the main H/P cells (MAIN_SEED)."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import synthetic_r3 as S
import tcdt
from synth_gen import simulate_paths

def rep_depth(sc, kw, rep):
    n = 1000
    X, y, l, ys, c, cell = simulate_paths(n + S.N_TEST, sc, seed=S.MAIN_SEED + rep, **kw)
    ids = X[0].index; keep = ids[~c.values]
    tr, te = ids[:n].intersection(keep), ids[n:].intersection(keep)
    out = []
    for depth, models in ((2, ("tcdt", "filtered", "landmark")), (3, ("tcdt", "filtered", "landmark"))):
        res = tcdt.run_policies(X, y, tr, te, tcdt.Params(maxdepth=depth), models=models, seed=rep)
        res["depth"] = depth; out.append(res)
    res = pd.concat(out, ignore_index=True); res["scenario"], res["rep"] = sc, rep
    return res

def rep_weak(sc, kw, rep):
    n = 1000
    X, y, l, ys, c, cell = simulate_paths(n + S.N_TEST, sc, seed=S.MAIN_SEED + rep, **kw)
    ids = X[0].index; keep = ids[~c.values]
    tr, te = ids[:n].intersection(keep), ids[n:].intersection(keep)
    res = tcdt.run_policies(X, y, tr, te, tcdt.Params(), models=("tcdt", "filtered", "landmark", "logit", "forest"), seed=rep)
    res["scenario"], res["rep"] = sc, rep
    return res

def main():
    t0 = time.time()
    base_saved = dict(S.BASE)
    d = S.load_design(); base = d[d.cell == "K4_e50"]
    jobs = [(r.scenario, S.cell_kw(r), rep) for _, r in base.iterrows() for rep in range(S.REPS)]
    dep = pd.concat(S.parallel(rep_depth, jobs), ignore_index=True)
    dep.to_csv(f"{S.OUT}/synthetic_r3_extra_depth_policies.csv", index=False)
    t1 = time.time()
    rows = []
    for sc in "HP":
        S.BASE = dict(S.BASE, g=3.0)
        kw = S.calibrate(sc, 4, 0.5); rows.append({"scenario": sc, **kw})
    des = pd.DataFrame(rows); des.to_csv(f"{S.OUT}/synthetic_r3_extra_weak_design.csv", index=False)
    jobs = [(r.scenario, {k: (int(r[k]) if k == "K" else float(r[k])) for k in list(S.BASE) + ["K", "censor"]}, rep)
            for _, r in des.iterrows() for rep in range(S.REPS)]
    weak = pd.concat(S.parallel(rep_weak, jobs), ignore_index=True)
    weak.to_csv(f"{S.OUT}/synthetic_r3_extra_weak_policies.csv", index=False)
    pd.DataFrame([{"part": "depth", "seconds": t1 - t0}, {"part": "weak", "seconds": time.time() - t1}]).to_csv(
        f"{S.OUT}/synthetic_r3_extra_runtimes.csv", index=False)
    S.BASE = base_saved                     # restore the generator defaults of synthetic_r3
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
