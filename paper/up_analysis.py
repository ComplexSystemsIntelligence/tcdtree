
"""up_analysis.py -- University of Pannonia dropout case study with the temporally consistent decision tree.
Inputs: up_students.csv, up_courses.csv, up_subjects.csv (pseudonymised) in the folder UP_DATA (default up_data).
Outputs: up_*.csv|json|txt in the folder UP_OUT (default results).  Usage:  python up_analysis.py"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import tcdt, up_case

OUT = os.environ.get("UP_OUT", "results")
DATA = os.environ.get("UP_DATA", "up_data")
N_JOBS = int(os.environ.get("UP_JOBS", os.cpu_count() or 1))
B_BOOT, CV_REPEATS, B_STAB = int(os.environ.get("UP_BOOT", "2000")), int(os.environ.get("UP_CV_REPEATS", "20")), int(os.environ.get("UP_STAB", "500"))
PAR = dict(alpha=0.05, minsplit=20, minbucket=7, maxdepth=2, tau=0.5)       # fixed in advance (partykit defaults, two levels per stage)
METRICS = ["accuracy", "sensitivity", "specificity", "precision", "f1", "balanced_accuracy", "mcc", "timely_sensitivity", "ahead_sensitivity"]
MODELS = ("tcdt", "landmark", "filtered", "retro", "stage1", "logit", "forest", "majority")

def score(y, pred, stage, last):
    return {**tcdt.classification_metrics(y, pred), **tcdt.timeliness_metrics(y, pred, stage, last)}

def bootstrap(y, last, preds, B=2000, seed=7):
    """Percentile intervals over test students for every policy and for TCDT minus each other policy."""
    rng = np.random.default_rng(seed)
    n = len(y); yv, lv = y.to_numpy(), last.to_numpy()
    P = {m: (p["pred"].loc[y.index].to_numpy(), p["stage"].loc[y.index].to_numpy()) for m, p in preds.items()}
    draws = {m: [] for m in P}
    for _ in range(B):
        idx = rng.integers(0, n, n)
        for m, (pr, sg) in P.items():
            draws[m].append(score(yv[idx], pr[idx], sg[idx], lv[idx]))
    rows = []
    D = {m: pd.DataFrame(d)[METRICS] for m, d in draws.items()}
    for m in P:
        point = score(yv, P[m][0], P[m][1], lv)
        for k in METRICS:
            rows.append({"model": m, "metric": k, "estimate": point[k], "lo": D[m][k].quantile(0.025), "hi": D[m][k].quantile(0.975)})
    for m in P:
        if m == "tcdt": continue
        diff = D["tcdt"] - D[m]
        pt_t, pt_m = score(yv, P["tcdt"][0], P["tcdt"][1], lv), score(yv, P[m][0], P[m][1], lv)
        for k in METRICS:
            rows.append({"model": f"tcdt_minus_{m}", "metric": k, "estimate": pt_t[k] - pt_m[k], "lo": diff[k].quantile(0.025), "hi": diff[k].quantile(0.975)})
    return pd.DataFrame(rows)

def cv_repeat(X, y, ids, par, r, folds=5, models=MODELS):
    return tcdt.repeated_cv(tcdt.subset(X, ids), y.loc[ids], tcdt.Params(**par), folds=folds, repeats=1, seed=1000 + r, models=models).assign(repeat=r)

def stage_variables(tree):
    """split variables per stage, and the variable at the top of the first stage"""
    used = {}
    for nd in tree.nodes():
        if nd.kind == "split":
            used.setdefault(nd.stage, set()).add(nd.feature)
    return used, (tree.root.feature if tree.root.kind == "split" else None)

def boot_refit(X, y, ids, par, b):
    rng = np.random.default_rng(50_000 + b)
    samp = rng.choice(len(ids), len(ids), replace=True)
    new_ids = pd.Index([f"b{j}" for j in range(len(ids))])
    Xb = []
    for x in X:                                          # resample students, keep each copy's own risk-set membership
        pos = pd.Series(np.arange(len(x)), index=x.index)
        keep = [(nid, pos[ids[s]]) for nid, s in zip(new_ids, samp) if ids[s] in pos.index]
        Xb.append(pd.DataFrame(x.to_numpy()[[p for _, p in keep]], index=[n for n, _ in keep], columns=x.columns))
    yb = pd.Series(y.loc[ids[samp]].to_numpy(), index=new_ids)
    t = tcdt.TCDT(tcdt.Params(**par)).fit(Xb, yb)
    used, root = stage_variables(t)
    return {"b": b, "root": root, "splits": t.summary()["splits"], **{f"t{k}": sorted(v) for k, v in used.items()}}

# ----------------------------------------------------------------------------
# 1. The complete analysis
# ----------------------------------------------------------------------------
def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    st, co, su = up_case.load(DATA)
    X, y, last, ys = up_case.state_tables(st, co, su)
    dev, test = st.index[st.cohort <= 2016], st.index[st.cohort >= 2017]
    par = tcdt.Params(**PAR)
    name = dict(zip(su.subject, su.name_en))
    def fmt(f, thr, left):
        if f.endswith("_failed"):
            return f"{name.get(f[:-7], f)}: {'no failed attempt' if left else 'failed attempt'}"
        return f"{name.get(f, f)}: {'completed' if left else 'not completed'}"

    # ---- G. description of the population --------------------------------------------------------------
    desc = st.groupby("cohort").agg(students=("dropout", "size"), dropout_within_8_semesters=("dropout_within_8_semesters", "sum"),
                                    dropout_any=("dropout", "sum"), graduated=("graduated", "sum")).reset_index()
    desc["set"] = np.where(desc.cohort <= 2016, "development", "test")
    desc.to_csv(f"{OUT}/up_cohorts.csv", index=False)
    risk = pd.DataFrame({"stage": range(1, 5), "at_risk": [len(x) for x in X], "variables": [x.shape[1] for x in X],
                         "events_among_at_risk": [int(y.loc[x.index].sum()) for x in X],
                         "leave_after_stage_dropout": [int(s.sum()) for s in ys]})
    for nm, ids in (("development", dev), ("test", test)):
        risk[f"at_risk_{nm}"] = [len(x.index.intersection(ids)) for x in X]
        risk[f"events_{nm}"] = [int(y.loc[x.index.intersection(ids)].sum()) for x in X]
    risk.to_csv(f"{OUT}/up_risk_sets.csv", index=False)

    # ---- A. tree on the development cohorts ------------------------------------------------------------
    Xdev = tcdt.subset(X, dev)
    tree = tcdt.TCDT(par).fit(Xdev, y.loc[dev])
    open(f"{OUT}/up_tree.txt", "w").write(tree.to_text(fmt=fmt))
    json.dump({"params": PAR, "n": len(dev), "summary": tree.summary(), "tree": tcdt.tree_to_dict(tree.root)}, open(f"{OUT}/up_tree.json", "w"))
    p_app = tree.predict(Xdev)
    apparent = score(y.loc[dev], p_app["pred"], p_app["stage"], last.loc[dev])

    # ---- B. temporal hold-out ---------------------------------------------------------------------------
    hold, preds = tcdt.run_policies(X, y, dev, test, par, models=MODELS, return_predictions=True, seed=1)
    hold.to_csv(f"{OUT}/up_holdout_metrics.csv", index=False)
    bootstrap(y.loc[test], last.loc[test], preds, B=B_BOOT).to_csv(f"{OUT}/up_holdout_bootstrap.csv", index=False)
    pt = preds["tcdt"].join(st[["cohort"]]).join(y.rename("y")).join(last.rename("last"))
    by_cohort = pd.DataFrame([{"cohort": c, "n": len(g), "events": int(g.y.sum()), **score(g.y, g.pred, g.stage, g["last"])} for c, g in pt.groupby("cohort")])
    by_cohort.to_csv(f"{OUT}/up_holdout_by_cohort.csv", index=False)

    # ---- B2. how firm are the hold-out labels?  Students still enrolled when the data were extracted ------------------------
    still = st.index[(st.dropout == 0) & (st.graduated == 0)]
    earlier = st[st.cohort <= 2016]
    reached = earlier[(earlier.semesters_enrolled >= 8) & ~((earlier.graduated == 1) & (earlier.semesters_enrolled <= 8))]
    left_at_8 = int(((reached.dropout == 1) & (reached.semesters_enrolled == 8)).sum())
    mat = [{"cohort": int(c), "students": len(g), "events": int(g.dropout_within_8_semesters.sum()), "still_enrolled": int(g.index.isin(still).sum()),
            "still_enrolled_with_fewer_than_8_semesters": int((g.index.isin(still) & (g.semesters_enrolled < 8)).sum()),
            "still_enrolled_with_exactly_8_semesters": int((g.index.isin(still) & (g.semesters_enrolled == 8)).sum())}
           for c, g in st[st.cohort >= 2017].groupby("cohort")]
    pd.DataFrame(mat).assign(earlier_cohorts_reached_8_without_degree=len(reached), of_which_left_with_exactly_8=left_at_8).to_csv(f"{OUT}/up_label_maturity.csv", index=False)
    rows = []
    subsets = {"all hold-out cohorts": test, "cohorts 2017-2018": test[st.loc[test, "cohort"] <= 2018],
               "without students still enrolled at extraction": test.difference(still)}
    for label, ids in subsets.items():
        for m, p in preds.items():
            rows.append({"hold_out": label, "model": m, "n": len(ids), "events": int(y.loc[ids].sum()),
                         **score(y.loc[ids], p["pred"].loc[ids], p["stage"].loc[ids], last.loc[ids])})
    pd.DataFrame(rows).to_csv(f"{OUT}/up_holdout_label_check.csv", index=False)
    # ceiling of the timing measures on the hold-out: events still at risk at the last / after the first decision time
    ev = test[(y.loc[test] == 1).to_numpy()]
    ceil = {"events": len(ev), "timely_ceiling_of_a_rule_applied_at_tK": float((last.loc[ev] >= len(X)).mean()),
            "ahead_ceiling": float((last.loc[ev] >= 2).mean())}

    # ---- C. repeated cross-validation on the development cohorts -----------------------------------------
    cv = pd.concat(Parallel(n_jobs=N_JOBS)(delayed(cv_repeat)(X, y, dev, PAR, r) for r in range(CV_REPEATS)), ignore_index=True)
    cv.to_csv(f"{OUT}/up_cv_repeats.csv", index=False)
    num = [c for c in cv.columns if c not in ("model", "repeat")]
    g = cv.groupby("model")[num]
    cvs = pd.concat([g.mean().add_suffix("_mean"), g.std().add_suffix("_sd"), g.quantile(0.025).add_suffix("_p2.5"), g.quantile(0.975).add_suffix("_p97.5")], axis=1)
    cvs.reset_index().to_csv(f"{OUT}/up_cv_summary.csv", index=False)

    # ---- D. stability of the selected variables ------------------------------------------------------------
    boots = Parallel(n_jobs=N_JOBS)(delayed(boot_refit)(X, y, dev, PAR, b) for b in range(B_STAB))
    rows = []
    for k in range(1, 5):
        cnt = pd.Series([v for b in boots for v in b.get(f"t{k}", [])]).value_counts()
        any_split = np.mean([len(b.get(f"t{k}", [])) > 0 for b in boots])
        for v, c in cnt.items():
            rows.append({"stage": k, "variable": v, "name": name.get(v, v), "selection_frequency": c / len(boots), "stage_has_split": any_split})
    pd.DataFrame(rows).to_csv(f"{OUT}/up_stability.csv", index=False)
    root_freq = pd.Series([str(b["root"]) for b in boots]).value_counts() / len(boots)
    root_freq.rename_axis("variable").rename("frequency").reset_index().assign(name=lambda d: d.variable.map(name)).to_csv(f"{OUT}/up_stability_root.csv", index=False)
    pd.DataFrame({"splits": [b["splits"] for b in boots]}).describe().to_csv(f"{OUT}/up_stability_size.csv")

    # ---- E. sensitivity analyses (one factor at a time; hold-out) ---------------------------------------------
    sens = []
    def run(label, value, par_kw=None, encoding="completed", target="dropout_within_8_semesters"):
        Xs, ysn, _, _ = up_case.state_tables(st, co, su, encoding=encoding, horizon_col=target)
        r = tcdt.run_policies(Xs, ysn, dev, test, tcdt.Params(**{**PAR, **(par_kw or {})}), models=("tcdt", "landmark", "filtered", "retro", "stage1"), seed=1)
        sens.append(r.assign(factor=label, value=str(value)))
    for v in (0.3, 0.4, 0.5, 0.6, 0.7): run("tau", v, {"tau": v})
    for v in (1, 2, 3): run("maxdepth", v, {"maxdepth": v})
    for v in (0.01, 0.05, 0.10): run("alpha", v, {"alpha": v})
    for v in (7, 15, 30): run("minbucket", v, {"minbucket": v, "minsplit": max(20, 2 * v)})
    run("encoding", "completed+failed", encoding="completed+failed")
    run("target", "dropout at any time", target="dropout")
    pd.concat(sens, ignore_index=True).to_csv(f"{OUT}/up_sensitivity.csv", index=False)

    # ---- F. hazard mode -----------------------------------------------------------------------------------
    hz = tcdt.TCDT(par, mode="hazard").fit(X, ys)                      # all students; unresolved ones contribute their completed semesters
    open(f"{OUT}/up_hazard_tree.txt", "w").write(hz.to_text(fmt=fmt))
    json.dump({"params": PAR, "n": len(st), "summary": hz.summary(), "tree": tcdt.tree_to_dict(hz.root)}, open(f"{OUT}/up_hazard_tree.json", "w"))
    H = hz.hazards(X)
    d = np.array([int(s.sum()) for s in ys]); nr = np.array([len(s) for s in ys])
    life = np.cumprod(1 - d / nr)
    h0 = tcdt.TCDT(tcdt.Params(**{**PAR, "maxdepth": 0}), mode="hazard").fit(X, ys).hazards(X)
    s0 = np.cumprod([1 - h0[f"h{k}"].dropna().iloc[0] for k in range(1, 5)])
    lv1 = {l.id: l for l in tcdt.leaves(hz.root)}
    rules = {}
    def walk(nd, conds):                                               # conditions that lead to every stage-1 cell
        if nd.kind == "split":
            walk(nd.left, conds + [fmt(nd.feature, nd.threshold, True)]); walk(nd.right, conds + [fmt(nd.feature, nd.threshold, False)])
        else:
            rules[nd.id] = "; ".join(conds) if conds else "all students"
    walk(hz.root, [])
    rows = []
    for lid, pos in tcdt.assign(hz.root, X[0]).items():
        ids = X[0].index[pos]
        surv, row = 1.0, {"stage1_cell": int(lid), "rule": rules[lid], "n": len(ids), "hazard_t1": lv1[lid].risk}
        for k in range(1, 5):                                           # life table inside the stage-1 cell
            atr = ys[k - 1].index.intersection(ids)
            surv *= (1 - ys[k - 1].loc[atr].mean()) if len(atr) else 1.0
            row[f"life_table_S{k}"] = surv; row[f"at_risk_t{k}"] = len(atr)
        rows.append(row)
    pd.DataFrame(rows).to_csv(f"{OUT}/up_hazard_stage1_cells.csv", index=False)
    pd.DataFrame({"stage": range(1, 5), "at_risk": nr, "events": d, "hazard": d / nr, "life_table_S": life, "tree_without_splits_S": s0,
                  "mean_leaf_hazard": [H[f"h{k}"].dropna().mean() for k in range(1, 5)]}).to_csv(f"{OUT}/up_hazard_lifetable.csv", index=False)
    # out-of-sample calibration of the hazard tree fitted on the development cohorts
    hzd = tcdt.TCDT(par, mode="hazard").fit(tcdt.subset(X, dev), [s.loc[s.index.intersection(dev)] for s in ys])
    Ht = hzd.hazards(tcdt.subset(X, test))
    cal = pd.DataFrame({"stage": range(1, 5), "test_at_risk": [len(ys[k - 1].index.intersection(test)) for k in range(1, 5)],
                        "test_with_prediction": [int(Ht[f"h{k}"].notna().sum()) for k in range(1, 5)],
                        "predicted_hazard": [Ht[f"h{k}"].dropna().mean() for k in range(1, 5)],
                        "observed_hazard": [ys[k - 1].loc[ys[k - 1].index.intersection(test)].mean() for k in range(1, 5)]})
    cal.to_csv(f"{OUT}/up_hazard_calibration.csv", index=False)

    json.dump({"apparent_development": apparent, "tree_summary": tree.summary(), "hazard_tree_summary": hz.summary(), "holdout_ceilings": ceil,
               "n_dev": len(dev), "n_test": len(test), "events_dev": int(y.loc[dev].sum()), "events_test": int(y.loc[test].sum()),
               "runtime_s": round(time.time() - t0, 1)}, open(f"{OUT}/up_summary.json", "w"), indent=1)

if __name__ == "__main__":
    main()
