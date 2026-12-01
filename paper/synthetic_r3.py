"""synthetic_r3.py -- round-3 synthetic studies for the TCDT paper.

Parts (python synthetic_r3.py <part> [<part> ...]):
  design   : calibrate the H/P cells (seed 999, 100 000 objects), write synthetic_r3_design.csv
  pilot    : 20 replicates per H/P cell with pilot seeds 900 000 + rep (tcdt, landmark, filtered, stage1)
  key      : key-task scenario of synthetic_study.py, n_train = 1000, 100 replicates, 3000 fresh test objects,
             every colabsim policy; check against the previous synthetic_policies.csv
  tpt      : the same key-task replicates with run_tpt (time-penalised tree); run in the 'sklong' environment
  hp       : the H/P grid, 100 replicates per cell, data seeds 3 000 000 + rep, with structure diagnostics
  capacity : capacity-matched comparison (20% alarm workload) for the main H and P cells
  capacity40 : supplementary capacity-matched comparison at 40% (added after the 20% run, see its docstring)
  summary  : summaries, paired differences, paper table
  figure   : two-panel figure (TCDT minus filtered cascade)
Environment: colabsim (numpy 2.0.2, pandas 2.2.2, scipy 1.14.1, scikit-learn 1.6.1); 'tpt' in sklong.
Every design choice below was fixed after the pilot and before any main run.
"""
import os, sys, time, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.environ.get("TCDT_CODE", HERE)
sys.path[:0] = [HERE, CODE]
os.environ["PYTHONPATH"] = os.pathsep.join([HERE, CODE] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))
import tcdt
from synth_gen import simulate_paths

OUT = os.environ.get("SYNTH_OUT", os.path.join(HERE, "results_r3", "synthetic"))
os.makedirs(OUT, exist_ok=True)
REF = os.environ.get("TCDT_REF", os.path.join(HERE, "reference"))   # previous result files (optional)
N_JOBS = int(os.environ.get("SYNTH_JOBS", os.cpu_count() or 1))
REPS, N_TEST, N_TRAIN = int(os.environ.get("SYNTH_R3_REPS", "100")), 3000, 1000
PILOT_SEED, MAIN_SEED, CAL_SEED = 900_000, 3_000_000, 999
KEY_MODELS = ("tcdt", "landmark", "filtered", "retro", "retro_path", "retro_na_path", "survtree", "stage1", "logit", "forest")
OLD_MODELS = ("tcdt", "landmark", "filtered", "retro", "stage1", "logit", "forest")
HP_MODELS = ("tcdt", "landmark", "filtered", "stage1", "retro", "retro_path", "survtree", "logit", "forest")
CAP_MODELS = ("tcdt", "filtered", "landmark")
CAPACITY, TAUS = 0.20, tuple(np.round(np.arange(0.05, 0.951, 0.05), 2))
METRICS = ("accuracy", "sensitivity", "specificity", "precision", "timely_sensitivity", "ahead_sensitivity",
           "splits", "rules", "expanded_splits", "questions")
# generator defaults (synth_gen.simulate_paths); the calibration shifts b1 and d_late by one common offset
BASE = dict(difficulty=0.0, g1=1.0, g12=2.5, b1=-3.0, g=5.0, b=-4.5, d_late=-1.5)
#        name             K  event target  unresolved target  test shift  n_train
CELLS = {"K4_e50":       (4, 0.50, 0.0, False, 1000),
         "K6_e50":       (6, 0.50, 0.0, False, 1000),
         "K4_e15":       (4, 0.15, 0.0, False, 1000),
         "K6_e15":       (6, 0.15, 0.0, False, 1000),
         "K4_e50_exit20": (4, 0.50, 0.2, False, 1000),
         "K4_e50_shift": (4, 0.50, 0.0, True, 1000),
         "K4_e50_n500":  (4, 0.50, 0.0, False, 500),
         "K4_e50_n2000": (4, 0.50, 0.0, False, 2000)}
PILOT_CELLS = ("K4_e50", "K6_e50", "K4_e15", "K6_e15", "K4_e50_exit20", "K4_e50_shift")
CAP_CELLS = ("K4_e50",)


def parallel(fn, jobs):
    from joblib import Parallel, delayed
    return Parallel(n_jobs=N_JOBS)(delayed(fn)(*j) for j in jobs)


# ----------------------------------------------------------------------------
# 1. Design: calibration of the H/P cells
# ----------------------------------------------------------------------------
def _rate(sc, kw, n=100_000):
    X, y, l, ys, c, cell = simulate_paths(n, sc, seed=CAL_SEED, **kw)
    return float(y[~c.values].mean()), float(c.mean())


def calibrate(sc, K, target, censor_target=0.0):
    """Common offset o of (b1, d_late) such that the event share among resolved objects is `target`;
    with censor_target > 0 the per-period exit probability is calibrated alternately (three rounds)."""
    c = 0.0
    for _ in range(3 if censor_target else 1):
        lo, hi = -4.0, 4.0
        for _ in range(22):
            o = (lo + hi) / 2
            kw = dict(BASE, b1=BASE["b1"] + o, d_late=BASE["d_late"] + o, K=K, censor=c)
            r, _ = _rate(sc, kw)
            lo, hi = (o, hi) if r < target else (lo, o)
        if censor_target:
            lo2, hi2 = 0.0, 0.5
            for _ in range(20):
                c = (lo2 + hi2) / 2; kw["censor"] = c
                _, cr = _rate(sc, kw)
                lo2, hi2 = (c, hi2) if cr < censor_target else (lo2, c)
            kw["censor"] = c
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in kw.items()}


def design():
    rows, cache = [], {}
    for sc in "HP":
        for name, (K, tgt, ct, shift, n) in CELLS.items():
            key = (K, tgt, ct)
            if (sc, key) not in cache:
                cache[(sc, key)] = calibrate(sc, K, tgt, ct)
            kw = cache[(sc, key)]
            r, cr = _rate(sc, kw)
            rows.append({"scenario": sc, "cell": name, "n_train": n, "test_shift": 0.5 if shift else 0.0, **kw,
                         "event_rate_resolved_cal": r, "unresolved_share_cal": cr})
    d = pd.DataFrame(rows)
    d.to_csv(f"{OUT}/synthetic_r3_design.csv", index=False)
    return d


def load_design():
    return pd.read_csv(f"{OUT}/synthetic_r3_design.csv")


def cell_kw(row):
    return {k: (int(row[k]) if k == "K" else float(row[k])) for k in list(BASE) + ["K", "censor"]}


# ----------------------------------------------------------------------------
# 2. Structure diagnostics of the fitted TCDT and of the filtered cascade
# ----------------------------------------------------------------------------
def driver(sc, k, cell):
    return f"s{k}_1" if sc == "P" else f"s{k}_{cell + 1}"


def tcdt_diagnostics(tree, sc, K, minsplit):
    """Stage subtrees (k >= 2): number, size of their training samples, subtrees without a split, and whether
    the first split of a subtree whose period-1 cell is fixed by its path is the true driver of that cell."""
    subs, t1 = [], {"defer": 0, "flag": 0, "split_vars": []}
    def rec(nd, cons, is_root):
        if nd is None:
            return
        if is_root and nd.stage >= 2:
            cell = cons["s1_1"] + 2 * cons["s1_2"] if ("s1_1" in cons and "s1_2" in cons) else None
            if sc == "P":
                truth = driver(sc, nd.stage, 0)
            else:
                truth = driver(sc, nd.stage, cell) if cell is not None else None
            subs.append({"stage": nd.stage, "n": nd.n, "split": nd.kind == "split",
                         "cell_known": cell is not None, "recovered": (nd.kind == "split" and truth is not None and nd.feature == truth)})
        if nd.stage == 1:
            if nd.kind == "split":
                t1["split_vars"].append(nd.feature)
            elif nd.action == tcdt.DEFER:
                t1["defer"] += 1
            elif nd.action == tcdt.FLAG:
                t1["flag"] += 1
        if nd.kind == "split":
            for child, val in ((nd.left, 0), (nd.right, 1)):
                c2 = dict(cons)
                if nd.feature in ("s1_1", "s1_2"):
                    c2[nd.feature] = val
                rec(child, c2, False)
        else:
            rec(nd.cont, cons, True)
    rec(tree.root, {}, True)
    s = pd.DataFrame(subs)
    out = {"t1_defer_cells": t1["defer"], "t1_flag_cells": t1["flag"],
           "t1_splits_on_A_B": sum(v in ("s1_1", "s1_2") for v in t1["split_vars"]), "t1_splits": len(t1["split_vars"])}
    if len(s) == 0:
        out.update(subtrees=0, subtrees_unsplit=0, subtree_n_median=np.nan, subtree_n_min=np.nan, subtrees_below_minsplit=0,
                   subtrees_t2=0, recovered_t2=np.nan, recovered_all=np.nan)
        return out
    known = s[s.cell_known] if sc == "H" else s
    out.update(subtrees=len(s), subtrees_unsplit=int((~s.split).sum()), subtree_n_median=float(s.n.median()),
               subtree_n_min=int(s.n.min()), subtrees_below_minsplit=int((s.n < minsplit).sum()),
               subtrees_t2=int((s.stage == 2).sum()),
               recovered_t2=float(known[known.stage == 2].recovered.mean()) if (known.stage == 2).any() else np.nan,
               recovered_all=float(known.recovered.mean()) if len(known) else np.nan)
    return out


def filtered_diagnostics(Xtr, ytr, par, sc, cells_tr):
    """Refit the filtered cascade exactly as tcdt.run_policies does and record, for every decision time k >= 2,
    how many of the true drivers of the deferred period-1 cells appear among the splits of the pooled tree."""
    open_tr = pd.Series(True, index=Xtr[0].index)
    found, needed = 0, 0
    for k, xtr in enumerate(Xtr, start=1):
        tr_ids = xtr.index[open_tr.loc[xtr.index].to_numpy()]
        if len(tr_ids) == 0:
            continue
        tree = tcdt.SingleTree(par, par.maxdepth).fit(xtr.loc[tr_ids], ytr)
        if k >= 2:
            feats = {nd.feature for nd in tcdt._iter_splits(tree.root)}
            cells = sorted(set(cells_tr.loc[tr_ids])) if sc == "H" else [0]
            drv = {driver(sc, k, c) for c in cells}
            found += len(drv & feats); needed += len(drv)
        open_tr.loc[tr_ids] = (tree.predict_risk(xtr.loc[tr_ids]) < par.tau).to_numpy()
    return {"filtered_drivers_found": found, "filtered_drivers_needed": needed,
            "filtered_driver_share": found / needed if needed else np.nan}


# ----------------------------------------------------------------------------
# 3. One H/P replicate
# ----------------------------------------------------------------------------
def hp_rep(sc, cellname, kw, n, shift, rep, seed_base, models, diagnostics=True):
    t0 = time.time()
    sh = np.r_[np.zeros(n), np.full(N_TEST, 0.5)] if shift else None
    X, y, l, ys, c, cell = simulate_paths(n + N_TEST, sc, seed=seed_base + rep, shift=sh, **kw)
    ids = X[0].index
    keep = ids[~c.values]
    tr, te = ids[:n].intersection(keep), ids[n:].intersection(keep)
    par = tcdt.Params()
    res = tcdt.run_policies(X, y, tr, te, par, models=models, seed=rep)
    res["scenario"], res["cell"], res["rep"] = sc, cellname, rep
    res["n_train_resolved"], res["n_test_resolved"] = len(tr), len(te)
    res["event_rate_test"] = float(y.loc[te].mean())
    res["unresolved_excluded"] = int(c.sum())
    diag = {}
    if diagnostics:
        Xtr = tcdt.subset(X, tr); ytr = y.loc[Xtr[0].index]
        tree = tcdt.TCDT(par).fit(Xtr, ytr)
        diag = {"scenario": sc, "cell": cellname, "rep": rep, **tcdt_diagnostics(tree, sc, kw["K"], par.minsplit),
                **filtered_diagnostics(Xtr, ytr, par, sc, cell)}
    res["seconds"] = time.time() - t0
    return res, diag


def pilot():
    d = load_design()
    jobs = []
    for _, r in d[d.cell.isin(PILOT_CELLS)].iterrows():
        for rep in range(20):
            jobs.append((r.scenario, r.cell, cell_kw(r), int(r.n_train), r.test_shift > 0, rep, PILOT_SEED,
                         ("tcdt", "landmark", "filtered", "stage1"), False))
    t0 = time.time()
    out = pd.concat([o[0] for o in parallel(hp_rep, jobs)], ignore_index=True)
    out.to_csv(f"{OUT}/synthetic_r3_pilot_policies.csv", index=False)
    s = paired(out, ["scenario", "cell"], comps=("filtered", "landmark"), metrics=("accuracy", "timely_sensitivity", "sensitivity"))
    s.to_csv(f"{OUT}/synthetic_r3_pilot_paired.csv", index=False)
    return time.time() - t0


def hp():
    d = load_design()
    jobs = [(r.scenario, r.cell, cell_kw(r), int(r.n_train), r.test_shift > 0, rep, MAIN_SEED, HP_MODELS, True)
            for _, r in d.iterrows() for rep in range(REPS)]
    t0 = time.time()
    out = parallel(hp_rep, jobs)
    pd.concat([o[0] for o in out], ignore_index=True).to_csv(f"{OUT}/synthetic_r3_hp_policies.csv", index=False)
    pd.DataFrame([o[1] for o in out]).to_csv(f"{OUT}/synthetic_r3_hp_structure.csv", index=False)
    return time.time() - t0


# ----------------------------------------------------------------------------
# 4. Capacity-matched comparison (20% of the test objects flagged)
# ----------------------------------------------------------------------------
def cap_rep(sc, cellname, kw, n, rep, capacity_level=CAPACITY):
    t0 = time.time()
    X, y, l, ys, c, cell = simulate_paths(n + N_TEST, sc, seed=MAIN_SEED + rep, **kw)
    ids = X[0].index; keep = ids[~c.values]
    tr, te = ids[:n].intersection(keep), ids[n:].intersection(keep)
    par = tcdt.Params(); taus = {}; grids = []
    for m in CAP_MODELS:                                   # threshold chosen on the training objects only
        taus[m], tab = tcdt.choose_tau_for_capacity(X, y, tr, m, capacity_level, TAUS, par, seed=11 + rep)
        tab["scenario"], tab["cell"], tab["rep"] = sc, cellname, rep; grids.append(tab)
    res, pr = tcdt.run_policies(X, y, tr, te, par, models=CAP_MODELS, seed=rep, return_predictions=True, tau_by_model=taus)
    res["tau"] = res.model.map(taus)
    res["test_alarm_rate"] = res.model.map({m: tcdt.alarm_rate(pr[m]["pred"]) for m in CAP_MODELS})
    res["scenario"], res["cell"], res["rep"], res["capacity"] = sc, cellname, rep, capacity_level
    res["seconds"] = time.time() - t0
    return res, pd.concat(grids)


def capacity(level=CAPACITY, suffix=""):
    d = load_design()
    jobs = [(r.scenario, r.cell, cell_kw(r), int(r.n_train), rep, level) for _, r in d[d.cell.isin(CAP_CELLS)].iterrows()
            for rep in range(REPS)]
    t0 = time.time()
    out = parallel(cap_rep, jobs)
    pd.concat([o[0] for o in out], ignore_index=True).to_csv(f"{OUT}/synthetic_r3_capacity{suffix}_policies.csv", index=False)
    pd.concat([o[1] for o in out], ignore_index=True).to_csv(f"{OUT}/synthetic_r3_capacity{suffix}_tau_grid.csv", index=False)
    return time.time() - t0


def capacity40():
    """Supplementary, added after the 20% run: with the t1-flagged cell holding about 29% of the objects, a 20%
    workload is not attainable by thresholding these trees (no replicate within 0.05 of 0.20 on test).  0.40 lies
    inside the attainable range of the cross-validated training alarm rates (about 0.29 to 0.5); it was chosen from
    those alarm rates only, not from any accuracy figure."""
    return capacity(0.40, "40")


# ----------------------------------------------------------------------------
# 5. Key-task scenario (replication of synthetic_study.py at n = 1000, extended policy panel)
# ----------------------------------------------------------------------------
def key_rep(rep, n=1000):
    t0 = time.time()
    seed = 10_000 * n + rep
    Xa, ya, la, _ = tcdt.simulate(n=n + N_TEST, seed=seed)
    ids = Xa[0].index
    res = tcdt.run_policies(Xa, ya, ids[:n], ids[n:], tcdt.Params(), models=KEY_MODELS, seed=rep)
    res["n"], res["rep"], res["scenario"], res["seconds"] = n, rep, "key", time.time() - t0
    return res


def tpt_rep(rep, n=1000):
    t0 = time.time()
    Xa, ya, la, _ = tcdt.simulate(n=n + N_TEST, seed=10_000 * n + rep)
    ids = Xa[0].index
    res = tcdt.run_tpt(Xa, ya, ids[:n], ids[n:], tcdt.Params(), seed=rep)
    res["n"], res["rep"], res["scenario"], res["seconds"] = n, rep, "key", time.time() - t0
    return res


def key():
    t0 = time.time()
    res = pd.concat(parallel(key_rep, [(r,) for r in range(REPS)]), ignore_index=True)
    res.to_csv(f"{OUT}/synthetic_r3_key_policies.csv", index=False)
    old_file = os.environ.get("OLD_SYNTH", os.path.join(REF, "r2", "synthetic_policies.csv"))
    if not os.path.exists(old_file):
        print("key: previous synthetic_policies.csv not found, reproduction check skipped")
        return time.time() - t0
    old = pd.read_csv(old_file)
    old = old[(old.scenario == "key") & (old.n == 1000)]
    rows = []
    for m in OLD_MODELS:
        a = res[res.model == m].set_index("rep").sort_index(); b = old[old.model == m].set_index("rep").sort_index()
        for col in [c for c in b.columns if c in a.columns and c not in ("model", "scenario", "n")]:
            x, z = a[col].astype(float), b[col].astype(float)
            both_nan = x.isna() & z.isna()
            diff = (x - z).abs().where(~both_nan, 0.0)
            rows.append({"model": m, "column": col, "replicates": len(b), "max_abs_diff": float(diff.max()),
                         "mean_new": float(x.mean()), "mean_old": float(z.mean()),
                         "equal_3dp_all_replicates": bool((x.round(3).fillna(-9) == z.round(3).fillna(-9)).all())})
    pd.DataFrame(rows).to_csv(f"{OUT}/synthetic_r3_key_check.csv", index=False)
    return time.time() - t0


def tpt():
    t0 = time.time()
    res = pd.concat(parallel(tpt_rep, [(r,) for r in range(REPS)]), ignore_index=True)
    res.to_csv(f"{OUT}/synthetic_r3_key_tpt.csv", index=False)
    return time.time() - t0


# ----------------------------------------------------------------------------
# 6. Summaries
# ----------------------------------------------------------------------------
def paired(df, by, focal="tcdt", comps=("filtered", "landmark"), metrics=METRICS):
    """focal minus comparator, replicate by replicate on the same data: mean, 2.5/97.5 percentiles over
    replicates (variability, not an equivalence test), share of replicates with focal better / tied."""
    rows = []
    for key_, g in df.groupby(by, sort=False):
        key_ = key_ if isinstance(key_, tuple) else (key_,)
        w0 = g.set_index(["rep", "model"])
        for m in metrics:
            if m not in w0.columns:
                continue
            w = w0[m].unstack("model")
            for other in comps:
                if focal not in w or other not in w:
                    continue
                d = (w[focal] - w[other]).dropna()
                lower_better = m in ("splits", "rules", "expanded_splits", "questions")
                better = (d < 0) if lower_better else (d > 0)
                rows.append({**dict(zip(by, key_)), "metric": m, "comparison": f"{focal} - {other}",
                             "mean_difference": d.mean(), "p2.5": d.quantile(0.025), "p97.5": d.quantile(0.975),
                             "share_focal_better": better.mean(), "share_tied": (d == 0).mean(), "replicates": len(d)})
    return pd.DataFrame(rows)


def describe(df, by, metrics=METRICS + ("test_alarm_rate", "tau", "unavailable", "uncovered", "open_defer_cells")):
    cols = [m for m in metrics if m in df.columns]
    g = df.groupby(by + ["model"], sort=False)[cols]
    mean = g.mean().add_suffix("_mean"); sd = g.std().add_suffix("_sd")
    return pd.concat([mean, sd], axis=1).reset_index()


def summary():
    key_ = pd.read_csv(f"{OUT}/synthetic_r3_key_policies.csv")
    if os.path.exists(f"{OUT}/synthetic_r3_key_tpt.csv"):
        key_ = pd.concat([key_, pd.read_csv(f"{OUT}/synthetic_r3_key_tpt.csv")], ignore_index=True)
    describe(key_, ["scenario"]).to_csv(f"{OUT}/synthetic_r3_key_summary.csv", index=False)
    comps = [m for m in key_.model.unique() if m != "tcdt"]
    paired(key_, ["scenario"], comps=comps, metrics=("accuracy", "sensitivity", "specificity", "precision", "timely_sensitivity",
                                                     "ahead_sensitivity")).to_csv(f"{OUT}/synthetic_r3_key_paired.csv", index=False)
    hp_ = pd.read_csv(f"{OUT}/synthetic_r3_hp_policies.csv")
    describe(hp_, ["scenario", "cell"]).to_csv(f"{OUT}/synthetic_r3_hp_summary.csv", index=False)
    P = paired(hp_, ["scenario", "cell"], comps=("filtered", "landmark", "logit", "forest"))
    P.to_csv(f"{OUT}/synthetic_r3_hp_paired.csv", index=False)
    st = pd.read_csv(f"{OUT}/synthetic_r3_hp_structure.csv")
    stc = st.groupby(["scenario", "cell"], sort=False).mean(numeric_only=True).drop(columns="rep").reset_index()
    stc.to_csv(f"{OUT}/synthetic_r3_hp_structure_summary.csv", index=False)
    for suffix in ("", "40"):
        f = f"{OUT}/synthetic_r3_capacity{suffix}_policies.csv"
        if not os.path.exists(f):
            continue
        cap = pd.read_csv(f)
        describe(cap, ["scenario", "cell"]).to_csv(f"{OUT}/synthetic_r3_capacity{suffix}_summary.csv", index=False)
        paired(cap, ["scenario", "cell"], comps=("filtered", "landmark"),
               metrics=("accuracy", "sensitivity", "specificity", "precision", "timely_sensitivity", "ahead_sensitivity",
                        "test_alarm_rate")).to_csv(f"{OUT}/synthetic_r3_capacity{suffix}_paired.csv", index=False)
    # compact paper table
    S = describe(hp_, ["scenario", "cell"]).set_index(["scenario", "cell", "model"])
    rows = []
    for (sc, cl), _ in hp_.groupby(["scenario", "cell"], sort=False):
        def pd_(metric, comp="filtered"):
            r = P[(P.scenario == sc) & (P.cell == cl) & (P.metric == metric) & (P.comparison == f"tcdt - {comp}")].iloc[0]
            return r
        a, t, l = pd_("accuracy"), pd_("timely_sensitivity"), pd_("accuracy", "landmark")
        g = hp_[(hp_.scenario == sc) & (hp_.cell == cl)]
        s_row = stc[(stc.scenario == sc) & (stc.cell == cl)].iloc[0]
        rows.append({"scenario": sc, "cell": cl, "event_rate_test": g.event_rate_test.mean(),
                     "n_train_resolved": g.n_train_resolved.mean(),
                     "acc_tcdt": S.loc[(sc, cl, "tcdt"), "accuracy_mean"], "acc_filtered": S.loc[(sc, cl, "filtered"), "accuracy_mean"],
                     "acc_landmark": S.loc[(sc, cl, "landmark"), "accuracy_mean"],
                     "d_acc_filtered": a.mean_difference, "d_acc_filtered_p2.5": a["p2.5"], "d_acc_filtered_p97.5": a["p97.5"],
                     "share_tcdt_better_acc": a.share_focal_better,
                     "d_acc_landmark": l.mean_difference, "d_acc_landmark_p2.5": l["p2.5"], "d_acc_landmark_p97.5": l["p97.5"],
                     "timely_tcdt": S.loc[(sc, cl, "tcdt"), "timely_sensitivity_mean"],
                     "timely_filtered": S.loc[(sc, cl, "filtered"), "timely_sensitivity_mean"],
                     "d_timely_filtered": t.mean_difference, "d_timely_filtered_p2.5": t["p2.5"], "d_timely_filtered_p97.5": t["p97.5"],
                     "splits_tcdt": S.loc[(sc, cl, "tcdt"), "splits_mean"], "splits_filtered": S.loc[(sc, cl, "filtered"), "splits_mean"],
                     "rules_tcdt": S.loc[(sc, cl, "tcdt"), "rules_mean"], "rules_filtered": S.loc[(sc, cl, "filtered"), "rules_mean"],
                     "expanded_splits_filtered": S.loc[(sc, cl, "filtered"), "expanded_splits_mean"],
                     "questions_tcdt": S.loc[(sc, cl, "tcdt"), "questions_mean"], "questions_filtered": S.loc[(sc, cl, "filtered"), "questions_mean"],
                     "tcdt_subtrees": s_row.subtrees, "tcdt_subtree_n_median": s_row.subtree_n_median,
                     "tcdt_subtrees_unsplit": s_row.subtrees_unsplit, "tcdt_driver_recovered": s_row.recovered_all,
                     "filtered_driver_share": s_row.filtered_driver_share})
    pd.DataFrame(rows).to_csv(f"{OUT}/synthetic_r3_paper_table.csv", index=False)


# ----------------------------------------------------------------------------
# 7. Figure
# ----------------------------------------------------------------------------
LABELS = {"K4_e50": "K = 4, 50% events", "K6_e50": "K = 6, 50% events", "K4_e15": "K = 4, 15% events",
          "K6_e15": "K = 6, 15% events", "K4_e50_exit20": "K = 4, 20% random exit", "K4_e50_shift": "K = 4, test shift +0.5 SD",
          "K4_e50_n500": "K = 4, n = 500", "K4_e50_n2000": "K = 4, n = 2000"}


def figure():
    import matplotlib as mpl
    if "IPython" not in sys.modules:
        mpl.use("Agg")                # keep the inline backend inside a notebook
    import matplotlib.pyplot as plt
    mpl.rcParams.update({"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "axes.titlelocation": "left",
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    P = pd.read_csv(f"{OUT}/synthetic_r3_hp_paired.csv")
    P = P[P.comparison == "tcdt - filtered"]
    order = list(CELLS)
    style = {"H": ("#D55E00", "o", "H: later effect depends on the path"), "P": ("#000000", "s", "P: later effect shared by all paths")}
    fig, axes = plt.subplots(1, 2, figsize=(4.76, 2.55), sharey=True, gridspec_kw={"wspace": 0.08})
    ypos = {c: len(order) - 1 - i for i, c in enumerate(order)}
    for ax, metric, title in zip(axes, ("accuracy", "timely_sensitivity"), ("Accuracy", "Timely sensitivity")):
        ax.axvline(0, color="#8c8c8c", lw=0.6, zorder=0)
        for sc, off in (("H", 0.17), ("P", -0.17)):
            col, mk, lab = style[sc]
            d = P[(P.scenario == sc) & (P.metric == metric)].set_index("cell").loc[order]
            y = np.array([ypos[c] for c in order]) + off
            ax.errorbar(d.mean_difference, y, xerr=[d.mean_difference - d["p2.5"], d["p97.5"] - d.mean_difference],
                        fmt=mk, ms=3.2, color=col, mfc=col if sc == "H" else "white", mew=0.8, elinewidth=0.8, capsize=0, label=lab)
        ax.set_xlabel(f"TCDT minus filtered cascade\n({title.lower()})")
        ax.margins(x=0.06)
        ax.set_yticks([ypos[c] for c in order]); ax.set_yticklabels([LABELS[c] for c in order])
        ax.set_ylim(-0.6, len(order) - 0.4)
    axes[0].set_title("a", fontweight="bold", loc="left", x=-0.02)
    axes[1].set_title("b", fontweight="bold", loc="left", x=-0.02)
    axes[1].tick_params(axis="y", length=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.56, 1.0), handletextpad=0.3, columnspacing=1.2)
    fig.subplots_adjust(left=0.30, right=0.985, top=0.86, bottom=0.2)
    fig.savefig(f"{OUT}/fig_synthetic_paths.pdf"); fig.savefig(f"{OUT}/fig_synthetic_paths.png", dpi=300)
    return fig


if __name__ == "__main__":
    parts = sys.argv[1:] or ["design", "pilot", "key", "hp", "capacity", "summary", "figure"]
    rt_file = f"{OUT}/synthetic_r3_runtimes.csv"
    rt = pd.read_csv(rt_file) if os.path.exists(rt_file) else pd.DataFrame(columns=["part", "seconds", "n_jobs"])
    for p in parts:
        t0 = time.time()
        globals()[p]()
        sec = time.time() - t0
        rt = pd.concat([rt[rt.part != p], pd.DataFrame([{"part": p, "seconds": round(sec, 1), "n_jobs": N_JOBS}])], ignore_index=True)
        rt.to_csv(rt_file, index=False)
        print(f"{p}: {sec:.1f} s", flush=True)
