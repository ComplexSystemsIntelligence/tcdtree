"""synthetic_study.py -- TCDT on a staged process whose structure is known.

Two scenarios, four training sizes, 100 replicates each; every replicate is evaluated on 3000 fresh objects.
  key        : the process of tcdt.simulate -- after period k an object leaves with a probability that depends
               only on the first task of that period ('s<k>_1', the key task)
  null_early : the departures after periods 1 and 2 are pure noise; only the key tasks of periods 3 and 4 matter
Outputs: synthetic_policies.csv (one row per replicate and policy), synthetic_recovery.csv (which variable
opens each stage subtree).  Usage:  python synthetic_study.py
"""
import os, time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import tcdt

OUT = os.environ.get("SYNTH_OUT", "results")
N_JOBS = int(os.environ.get("SYNTH_JOBS", os.cpu_count() or 1))
SIZES, REPS, N_TEST = (200, 500, 1000, 2000), int(os.environ.get("SYNTH_REPS", "100")), 3000
SCENARIOS = ("key", "null_early")
MODELS = ("tcdt", "landmark", "filtered", "retro", "stage1", "logit", "forest")


def simulate_null(n, seed):
    """Variant of the synthetic process in which the first two periods carry no signal."""
    rng = np.random.default_rng(seed); sig = lambda z: 1/(1+np.exp(-z))
    K, m = 4, 4
    ids = pd.Index([f"o{i:05d}" for i in range(n)], name="id")
    alive = np.ones(n, bool); state = {}; X = []; ys = []; last = np.zeros(n, int)
    for k in range(1, K+1):
        for name in list(state):
            again = alive & (state[name] == 1)
            state[name] = np.where(again & (rng.random(n) < 0.5), 0, state[name])
        for j in range(1, m+1):
            state[f"s{k}_{j}"] = np.where(alive, (rng.random(n) < 0.25).astype(int), 1)
        last[alive] = k
        X.append(pd.DataFrame({c: v[alive] for c, v in state.items()}, index=ids[alive]).astype(float))
        logit = -1.9 if k <= 2 else -3.0 + 3.0 * state[f"s{k}_1"]
        leave = alive & (rng.random(n) < sig(logit))
        ys.append(pd.Series(leave[alive].astype(int), index=ids[alive])); alive &= ~leave
    return X, pd.Series((~alive).astype(int), index=ids), pd.Series(last, index=ids), ys


def stage_root_features(tree):
    """Split variable at the top of every stage subtree (None when that subtree has no split)."""
    out = {}
    def rec(nd, is_stage_root):
        if nd is None: return
        if is_stage_root:
            out.setdefault(nd.stage, []).append(nd.feature if nd.kind == "split" else None)
        if nd.kind == "split":
            rec(nd.left, False); rec(nd.right, False)
        else:
            rec(nd.cont, True)
    rec(tree.root, True)
    return out


def one_rep(n, rep, scenario):
    """One replicate: simulate n training and N_TEST test objects, evaluate every policy, record the stage roots."""
    seed = 10_000 * n + rep
    Xa, ya, la, _ = simulate_null(n + N_TEST, seed) if scenario == "null_early" else tcdt.simulate(n=n + N_TEST, seed=seed)
    ids = Xa[0].index
    tr, te = ids[:n], ids[n:]
    par = tcdt.Params()
    res = tcdt.run_policies(Xa, ya, tr, te, par, models=MODELS, seed=rep)
    res["n"] = n; res["rep"] = rep; res["scenario"] = scenario
    tree = tcdt.TCDT(par).fit(tcdt.subset(Xa, tr), ya.loc[tr])
    rf = stage_root_features(tree)
    rec = {"n": n, "rep": rep, "scenario": scenario}
    for k in range(1, 5):
        feats = rf.get(k, [])
        split = [f for f in feats if f is not None]
        rec[f"subtrees_t{k}"] = len(feats); rec[f"split_t{k}"] = len(split)
        rec[f"key_t{k}"] = sum(f == f"s{k}_1" for f in split)
    return res, rec


# ----------------------------------------------------------------------------
# 1. Summary and driver
# ----------------------------------------------------------------------------
def summarise(sim_res, sim_rec):
    """The numbers quoted in the paper."""
    key = sim_res[(sim_res.scenario == "key") & (sim_res.n == 1000)]
    cols = ["accuracy", "sensitivity", "specificity", "timely_sensitivity", "splits", "tci"]
    table = key.groupby("model")[cols].agg(["mean", "std"]).loc[["tcdt", "landmark", "filtered", "logit", "forest", "stage1", "retro"]]
    r = sim_rec[sim_rec.scenario == "key"].groupby("n").sum(numeric_only=True)
    recovery = pd.DataFrame({f"t{k}": r[f"key_t{k}"] / r[f"subtrees_t{k}"] for k in range(1, 5)})
    recovery_split = pd.DataFrame({f"t{k}": r[f"key_t{k}"] / r[f"split_t{k}"] for k in range(1, 5)})
    nul = sim_rec[sim_rec.scenario == "null_early"]
    notes = {"null_early: replicates with a split at t1": int((nul.split_t1 > 0).sum()), "null_early: replicates": len(nul),
             "key, n=1000: share of replicates in which the unconstrained tree has TCI < 1": float((key[key.model == "retro"].tci < 1).mean())}
    by_n = sim_res[sim_res.scenario == "key"].groupby(["model", "n"]).accuracy.mean().unstack()
    notes["null_early: Wilson 95% interval of the share of replicates with a split at t1"] = wilson(int((nul.split_t1 > 0).sum()), len(nul))
    return table, recovery, recovery_split, by_n, notes


def wilson(k, n, z=1.959964):
    """Wilson score interval for a proportion."""
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


def paired_differences(sim_res, n=1000, focal="tcdt", metrics=("accuracy", "sensitivity", "specificity", "timely_sensitivity", "ahead_sensitivity")):
    """TCDT minus every other policy, replicate by replicate (same data in both): mean and 2.5%/97.5% percentiles."""
    key = sim_res[(sim_res.scenario == "key") & (sim_res.n == n)].set_index(["rep", "model"])
    rows = []
    for m in metrics:
        w = key[m].unstack("model")
        for other in [c for c in w.columns if c != focal]:
            d = w[focal] - w[other]
            rows.append({"metric": m, "comparison": f"{focal} - {other}", "mean_difference": d.mean(), "p2.5": d.quantile(0.025),
                         "p97.5": d.quantile(0.975), "se": d.std(ddof=1) / np.sqrt(len(d)), "replicates": len(d)})
    return pd.DataFrame(rows)


def main(reps=REPS, sizes=SIZES, n_jobs=N_JOBS):
    t0 = time.time()
    jobs = [(n, r, sc) for sc in SCENARIOS for n in sizes for r in range(reps)]
    out = Parallel(n_jobs=n_jobs)(delayed(one_rep)(*j) for j in jobs)
    sim_res = pd.concat([o[0] for o in out], ignore_index=True)
    sim_rec = pd.DataFrame([o[1] for o in out])
    os.makedirs(OUT, exist_ok=True)
    sim_res.to_csv(f"{OUT}/synthetic_policies.csv", index=False); sim_rec.to_csv(f"{OUT}/synthetic_recovery.csv", index=False)
    print(f"synthetic study: {len(jobs)} replicates in {time.time() - t0:.0f} s")
    return sim_res, sim_rec


if __name__ == "__main__":
    main()
