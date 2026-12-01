"""up_r3.py -- round-3 analyses of the University of Pannonia dropout case (KAIS revision).

Run in the pinned paper environment (Python 3.12, numpy 2.0.2, pandas 2.2.2, scipy 1.14.1,
scikit-learn 1.6.1) after `python up_r3_tpt.py` has been run in the scikit-longitudinal environment.
Inputs : up_data/up_students.csv, up_courses.csv, up_subjects.csv (pseudonymised, never distributed).
Outputs: results_r3/up_r3_*.csv / .png / .pdf, aggregate numbers only.
Sections: 1 calendar audit, 2 rolling and retrospective evaluation, 3 bootstrap, 4 workload and
capacity-matched comparison, 5 structure and first-split stability, 6 hazard mode out of sample,
7 false alarms and students still enrolled at extraction.  All design choices are fixed below,
before any test result is computed; thresholds are chosen on training cohorts only."""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"                                            # one BLAS thread per worker
import sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import tcdt, up_case
from up_analysis import boot_refit

OUT = os.environ.get("UP_OUT", os.path.join("results_r3", "up")); DATA = os.environ.get("UP_DATA", "up_data")
PRIV = os.environ.get("UP_PRIVATE", "up_private_tmp")              # per-student TpT predictions (private)
OLD = os.environ.get("UP_OLD", os.path.join(os.environ.get("TCDT_REF", os.path.join(HERE, "reference")), "r2"))                  # previous result files, for the reproduction check
N_JOBS = int(os.environ.get("UP_JOBS", os.cpu_count() or 1))
B_BOOT, B_STAB = int(os.environ.get("UP_R3_BOOT", "2000")), int(os.environ.get("UP_R3_STAB", "200"))
PAR = dict(alpha=0.05, minsplit=20, minbucket=7, maxdepth=2, tau=0.5)
MODELS = ("tcdt", "landmark", "filtered", "logit", "forest", "stage1", "retro", "retro_path", "retro_na_path",
          "survtree", "majority")
OLD_MODELS = ("tcdt", "landmark", "filtered", "retro", "stage1", "logit", "forest", "majority")
TREE_MODELS = ("tcdt", "landmark", "filtered", "stage1", "retro", "retro_path", "retro_na_path", "survtree")
TEST_COHORTS = (2017, 2018, 2019)
# training cohorts per test cohort: labels resolved before the first decision of the test cohort (Section 1)
DESIGNS = {"rolling": {c: tuple(range(2010, c - 3)) for c in TEST_COHORTS},          # 2017 <- 2010-2013, ...
           "rolling_lag5": {c: tuple(range(2010, c - 4)) for c in TEST_COHORTS}}     # one more year of slack
POOLS = {"2017-2018": (2017, 2018), "2019": (2019,), "2017-2019": (2017, 2018, 2019)}
CAPACITIES = (0.10, 0.20, 0.30, 0.40)
TAUS = tuple(float(t) for t in np.round(np.arange(0.05, 0.951, 0.025), 3)) + (0.96, 0.97, 0.98, 0.99, 0.995, 1.0)
# the upper end 0.96-1.0 was added after a first run: the training-CV alarm rates of most policies at tau = 0.95
# were still above the 10% capacity (up_r3_capacity_tau_grid.csv); see the methods note
CAP_MODELS = ("tcdt", "landmark", "filtered", "stage1", "survtree", "logit", "forest")
METRICS = ["accuracy", "sensitivity", "specificity", "precision", "f1", "balanced_accuracy", "mcc",
           "timely_sensitivity", "ahead_sensitivity", "alarm_rate", "actionable_0", "actionable_2"]
DELTAS = (0.0, 2.0)          # actionable_0: >= 1 more active semester after the alarm; actionable_2: >= 2
EXTRACT_CS = 26              # calendar semester index of the spring semester 2022/23 (1 = autumn 2010/11)
RUNTIME = []

def cs(c, s):                # calendar semester index of the s-th semester of a cohort entering in autumn c
    return 2 * (c - 2010) + s

def cal(c, s):               # end of that semester (end of its examination period), as a label
    return f"Jan/Feb {c + (s + 1) // 2}" if s % 2 else f"Jun/Jul {c + s // 2}"

def tick(label, t0):
    RUNTIME.append({"section": label, "runtime_s": round(time.time() - t0, 1)})
    print(f"[{label}] {time.time() - t0:.1f}s", flush=True)

# ----------------------------------------------------------------------------
# scoring
# ----------------------------------------------------------------------------
def score(y, pred, stage, last, active, passive=None):
    """classification + timeliness + workload + lead in active semesters (lead = last active semester - alarm stage)."""
    y, pred, stage = np.asarray(y).astype(int), np.asarray(pred).astype(int), np.asarray(stage).astype(int)
    out = {**tcdt.classification_metrics(y, pred), **tcdt.timeliness_metrics(y, pred, stage, last)}
    out["alarm_rate"] = float(pred.mean())
    out.update(tcdt.lead_time_metrics(y, pred, stage, np.asarray(active, float), [1, 2, 3, 4], DELTAS))
    return out

def pool_preds(preds_by_cohort, cohorts):
    """concatenate the per-cohort predictions {cohort: {model: DataFrame}} over the given cohorts"""
    models = set.intersection(*[set(preds_by_cohort[c]) for c in cohorts])
    return {m: pd.concat([preds_by_cohort[c][m] for c in cohorts]) for m in models}

def bootstrap(ids, y, last, active, preds, B=B_BOOT, seed=7, ref="tcdt"):
    """percentile intervals over test students; paired differences ref minus every other policy."""
    rng = np.random.default_rng(seed)
    yv, lv, av = y.loc[ids].to_numpy(), last.loc[ids].to_numpy(), active.loc[ids].to_numpy()
    P = {m: (p["pred"].loc[ids].to_numpy(), p["stage"].loc[ids].to_numpy()) for m, p in preds.items()}
    n = len(ids)
    draws = {m: [] for m in P}
    for _ in range(B):
        idx = rng.integers(0, n, n)
        for m, (pr, sg) in P.items():
            draws[m].append(score(yv[idx], pr[idx], sg[idx], lv[idx], av[idx]))
    D = {m: pd.DataFrame(d)[METRICS] for m, d in draws.items()}
    pts = {m: score(yv, P[m][0], P[m][1], lv, av) for m in P}
    rows = []
    for m in P:
        for k in METRICS:
            rows.append({"model": m, "metric": k, "estimate": pts[m][k], "lo": D[m][k].quantile(0.025), "hi": D[m][k].quantile(0.975)})
    for m in P:
        if m == ref:
            continue
        diff = D[ref] - D[m]
        for k in METRICS:
            rows.append({"model": f"{ref}_minus_{m}", "metric": k, "estimate": pts[ref][k] - pts[m][k],
                         "lo": diff[k].quantile(0.025), "hi": diff[k].quantile(0.975)})
    return pd.DataFrame(rows)

def stage_yield(preds, y, models):
    rows = []
    for m in models:
        p = preds[m]; yy = y.loc[p.index]
        r = {"model": m, "n": len(p), "events": int(yy.sum()), "alarms": int(p.pred.sum())}
        for k in range(1, 5):
            r[f"true_alarms_t{k}"] = int(((p.pred == 1) & (p.stage == k) & (yy == 1)).sum())
            r[f"false_alarms_t{k}"] = int(((p.pred == 1) & (p.stage == k) & (yy == 0)).sum())
        r["true_alarms_after_t1"] = sum(r[f"true_alarms_t{k}"] for k in (2, 3, 4))
        r["false_alarms_after_t1"] = sum(r[f"false_alarms_t{k}"] for k in (2, 3, 4))
        rows.append(r)
    return pd.DataFrame(rows)

def cap_tau_table(X, y, train_ids, model, par):
    """cross-validated alarm rate of every tau on the training cohorts (tcdt.choose_tau_for_capacity)."""
    _, tab = tcdt.choose_tau_for_capacity(X, y, train_ids, model, CAPACITIES[0], TAUS, par)
    return tab

def pick_tau(tab, capacity):
    """the selection rule of tcdt.choose_tau_for_capacity applied to its table (identical to calling it per capacity)"""
    j = int(np.argmin(np.abs(tab["cv_alarm_rate"].to_numpy() - capacity) + 1e-9 * np.arange(len(tab))))
    return float(tab["tau"].iloc[j]), float(tab["cv_alarm_rate"].iloc[j])

# ----------------------------------------------------------------------------
def main():
    T0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    st, co, su = up_case.load(DATA)
    X, y, last, ys = up_case.state_tables(st, co, su)
    active, passive = st.active_semesters, st.semesters_enrolled - st.active_semesters
    par = tcdt.Params(**PAR)
    status = pd.Series(np.where(st.graduated == 1, "degree", np.where(st.dropout == 1, "dropout", "still_enrolled")), index=st.index)

    # ===== 1. calendar audit ==================================================================================
    t0 = time.time()
    left = (st.dropout == 1) | (st.graduated == 1)
    s_star = pd.Series(np.where(left & (st.semesters_enrolled <= 8), st.semesters_enrolled, 8), index=st.index)
    #   s_star: enrolled semester after which the 8-semester label is fixed (departure, or completion of the 8th)
    cal_elapsed = 2 * (2023 - st.cohort)                          # calendar semesters from entry to spring 2022/23
    gap = (cal_elapsed - st.semesters_enrolled).where(status == "still_enrolled")
    rows = []
    for c, g in st.groupby("cohort"):
        ids = g.index
        r = {"cohort": int(c), "students": len(g), "events_8sem": int(g.dropout_within_8_semesters.sum()),
             "dropout_any": int(g.dropout.sum()), "degree": int(g.graduated.sum()), "still_enrolled_at_extraction": int((status[ids] == "still_enrolled").sum()),
             "still_enrolled_fewer_than_8_enrolled": int(((status[ids] == "still_enrolled") & (g.semesters_enrolled < 8)).sum()),
             "still_enrolled_exactly_8_enrolled": int(((status[ids] == "still_enrolled") & (g.semesters_enrolled == 8)).sum()),
             "still_enrolled_with_calendar_gap": int((gap[ids] > 0).sum()),
             "with_passive_semester": int((passive[ids] > 0).sum()),
             "events_with_passive_semester": int(((passive[ids] > 0) & (g.dropout_within_8_semesters == 1)).sum()),
             "max_semesters_enrolled": int(g.semesters_enrolled.max()),
             "label_fixed_after_enrolled_sem8_n": int((s_star[ids] == 8).sum()),
             "events_with_exactly_8_enrolled": int(((g.dropout == 1) & (g.semesters_enrolled == 8)).sum()),
             "entry": f"Sep {c}", "t1_first_decision": cal(c, 1), "t4_if_no_passive": cal(c, 4),
             "end_of_enrolled_sem8_if_no_gap": cal(c, 8), "label_resolved_if_no_gap": f"Sep/Oct {c + 4}",
             "label_resolved_before_extraction": bool(cs(c, 8) < EXTRACT_CS)}
        for d, spec in DESIGNS.items():
            for tc, trc in spec.items():
                if c in trc and c == max(trc):
                    r[f"youngest_training_cohort_of_{d}"] = tc
        rows.append(r)
    calendar = pd.DataFrame(rows)
    # labels not yet fixed at the freeze date (first decision of the test cohort), assuming no calendar gap
    unres = []
    designs_all = {**DESIGNS, "retrospective": {tc: tuple(range(2010, 2017)) for tc in (2017,)}}
    for d, spec in designs_all.items():
        for tc, trc in spec.items():
            for c in trc:
                ids = st.index[st.cohort == c]
                slack = 2 * (tc - c) - s_star[ids]                  # calendar semesters to spare at the freeze
                unres.append({"design": d, "test_cohort": tc, "freeze": cal(tc, 1), "training_cohort": c, "students": len(ids),
                              "labels_unresolved_at_freeze_no_gap": int((slack < 0).sum()),
                              "events_unresolved_at_freeze_no_gap": int(((slack < 0) & (st.dropout_within_8_semesters[ids] == 1)).sum()),
                              "labels_with_zero_slack": int((slack == 0).sum())})
    unres = pd.DataFrame(unres)
    calendar.to_csv(f"{OUT}/up_r3_calendar_cohorts.csv", index=False)
    unres.to_csv(f"{OUT}/up_r3_label_resolution_at_freeze.csv", index=False)
    early = st[(st.graduated == 1) & (st.active_semesters <= 3)]
    comp = co.assign(done=co.first_completed_sem.notna()).groupby("pid").done.sum()
    first_sem_done = co[co.first_completed_sem == 1].groupby("pid").size()
    pd.DataFrame([{"students": len(early), "cohorts": ";".join(map(str, sorted(early.cohort))),
                   "active_semesters": ";".join(map(str, sorted(early.active_semesters))),
                   "passive_semesters_total": int(passive[early.index].sum()),
                   "courses_completed_min": int(comp.reindex(early.index).min()), "courses_completed_max": int(comp.reindex(early.index).max()),
                   "courses_recorded_completed_in_active_sem1_total": int(first_sem_done.reindex(early.index).fillna(0).sum()),
                   "in_hold_out_cohorts": int((early.cohort >= 2017).sum())}]).to_csv(f"{OUT}/up_r3_early_degree.csv", index=False)
    # semester index of course records: active or enrolled?
    cm = co.groupby("pid").agg(maxreg=("first_registered_sem", "max"), maxcomp=("first_completed_sem", "max"))
    jj = st.join(cm)
    pd.DataFrame([{"students": len(st), "students_with_course_records": int(jj.maxreg.notna().sum()),
                   "records_beyond_active_semesters": int((jj.maxreg > jj.active_semesters).sum() + (jj.maxcomp > jj.active_semesters).sum()),
                   "with_passive_semester": int((passive > 0).sum()),
                   "with_passive_and_last_record_in_last_active_semester": int(((passive > 0) & (jj.maxreg == jj.active_semesters)).sum()),
                   "passive_semesters_degree": int(passive[status == "degree"].gt(0).sum()),
                   "passive_semesters_dropout": int(passive[status == "dropout"].gt(0).sum()),
                   "passive_semesters_still_enrolled": int(passive[status == "still_enrolled"].gt(0).sum()),
                   "still_enrolled_total": int((status == "still_enrolled").sum()),
                   "still_enrolled_with_calendar_gap": int((gap > 0).sum()),
                   "semesters_enrolled_exceeding_calendar": int((st.semesters_enrolled > cal_elapsed).sum()),
                   "events_8sem": int(st.dropout_within_8_semesters.sum()),
                   "events_with_active_semesters_le_4": int(((st.dropout_within_8_semesters == 1) & (st.active_semesters <= 4)).sum())}]
                 ).to_csv(f"{OUT}/up_r3_calendar_checks.csv", index=False)
    tick("1 calendar audit", t0)

    # ===== 2. evaluations ======================================================================================
    t0 = time.time()
    res_rows, preds = [], {d: {} for d in DESIGNS}
    for d, spec in DESIGNS.items():
        for tc, trc in spec.items():
            tr, te = st.index[st.cohort.isin(trc)], st.index[st.cohort == tc]
            t1 = time.time()
            r, p = tcdt.run_policies(X, y, tr, te, par, models=MODELS, return_predictions=True, seed=1)
            res_rows.append(r.assign(design=d, test_cohort=tc, train_cohorts=f"{min(trc)}-{max(trc)}", n_train=len(tr), n_test=len(te),
                                     runtime_s=round(time.time() - t1, 1)))
            preds[d][tc] = p
    # retrospective split (previous manuscript): train 2010-2016, test 2017-2019
    dev, test = st.index[st.cohort <= 2016], st.index[st.cohort >= 2017]
    r, p_retro = tcdt.run_policies(X, y, dev, test, par, models=MODELS, return_predictions=True, seed=1)
    res_rows.append(r.assign(design="retrospective", test_cohort="2017-2019", train_cohorts="2010-2016", n_train=len(dev), n_test=len(test)))
    per_fit = pd.concat(res_rows, ignore_index=True)
    # TpT (computed by up_r3_tpt.py in the scikit-longitudinal environment)
    def tpt_pred(d, c, m):
        return pd.read_csv(f"{PRIV}/pred_{d}_{c}_{m}.csv", index_col=0)
    if os.path.exists(f"{OUT}/up_r3_tpt_metrics.csv") and os.path.exists(f"{PRIV}/pred_retrospective_2017-2019_tpt.csv"):
        tpt = pd.read_csv(f"{OUT}/up_r3_tpt_metrics.csv")
        for tc in TEST_COHORTS:
            for m in ("tpt", "tpt_path"):
                preds["rolling"][tc][m] = tpt_pred("rolling", tc, m)
        for m in ("tpt", "tpt_path"):
            p_retro[m] = tpt_pred("retrospective", "2017-2019", m)
        per_fit = pd.concat([per_fit, tpt.assign(test_cohort=tpt.test_cohort.astype(str))], ignore_index=True)
    else:
        print("TpT results not found (run up_r3_tpt.py in the scikit-longitudinal environment first): TpT rows skipped")
    per_fit.to_csv(f"{OUT}/up_r3_per_fit_metrics.csv", index=False)
    # reproduction check of the previous hold-out table
    if not os.path.exists(f"{OLD}/up_holdout_metrics.csv"):
        print("previous up_holdout_metrics.csv not found: reproduction check skipped")
        old = pd.DataFrame(columns=["model"]).set_index("model")
    else:
        old = pd.read_csv(f"{OLD}/up_holdout_metrics.csv").set_index("model")
    new = per_fit[per_fit.design == "retrospective"].set_index("model")
    chk = []
    for m in OLD_MODELS:
        for k in [c for c in old.columns if c in new.columns and pd.api.types.is_numeric_dtype(old[c])]:
            a, b = old.at[m, k], new.at[m, k]
            chk.append({"model": m, "metric": k, "previous": a, "now": b, "equal": bool((pd.isna(a) and pd.isna(b)) or np.isclose(a, b, rtol=0, atol=1e-12))})
    chk = pd.DataFrame(chk); chk.to_csv(f"{OUT}/up_r3_reproduction_check.csv", index=False)
    print("reproduction: all equal =", bool(chk.equal.all()), "| differing cells:", int((~chk.equal).sum()))
    # pooled metrics
    pooled = []
    for d in DESIGNS:
        for pn, cohorts in POOLS.items():
            P = pool_preds(preds[d], cohorts)
            for m, p in P.items():
                ids = p.index
                pooled.append({"design": d, "pool": pn, "model": m, "n": len(ids), "events": int(y.loc[ids].sum()),
                               **score(y.loc[ids], p.pred, p.stage, last.loc[ids], active.loc[ids])})
    for pn, cohorts in POOLS.items():
        ids = test[st.loc[test, "cohort"].isin(cohorts).to_numpy()]
        for m, p in p_retro.items():
            pooled.append({"design": "retrospective", "pool": pn, "model": m, "n": len(ids), "events": int(y.loc[ids].sum()),
                           **score(y.loc[ids], p.pred.loc[ids], p.stage.loc[ids], last.loc[ids], active.loc[ids])})
    pooled = pd.DataFrame(pooled); pooled.to_csv(f"{OUT}/up_r3_pooled_metrics.csv", index=False)
    tick("2 evaluations", t0)

    # ===== 3. bootstrap ==========================================================================================
    t0 = time.time()
    jobs = []
    for pn, cohorts in POOLS.items():
        P = pool_preds(preds["rolling"], cohorts)
        jobs.append(("rolling", pn, P))
        ids = test[st.loc[test, "cohort"].isin(cohorts).to_numpy()]
        jobs.append(("retrospective", pn, {m: p.loc[ids] for m, p in p_retro.items()}))
    boots = Parallel(n_jobs=min(N_JOBS, len(jobs)))(delayed(bootstrap)(next(iter(P.values())).index, y, last, active, P) for _, _, P in jobs)
    pd.concat([b.assign(design=d, pool=pn) for (d, pn, _), b in zip(jobs, boots)], ignore_index=True).to_csv(f"{OUT}/up_r3_bootstrap.csv", index=False)
    tick("3 bootstrap", t0)

    # ===== 4. workload: stage-wise yield and capacity-matched comparison ===========================================
    t0 = time.time()
    ylist = []
    for pn, cohorts in POOLS.items():
        P = pool_preds(preds["rolling"], cohorts)
        ylist.append(stage_yield(P, y, sorted(P, key=lambda m: (m not in MODELS, m))).assign(design="rolling", pool=pn))
        ids = test[st.loc[test, "cohort"].isin(cohorts).to_numpy()]
        ylist.append(stage_yield({m: p.loc[ids] for m, p in p_retro.items()}, y, sorted(p_retro, key=lambda m: (m not in MODELS, m))).assign(design="retrospective", pool=pn))
    pd.concat(ylist, ignore_index=True).to_csv(f"{OUT}/up_r3_stage_yield.csv", index=False)
    # tau per (test cohort, model): CV alarm rate on the training cohorts only
    tasks = [(tc, m) for tc in TEST_COHORTS for m in CAP_MODELS]
    tabs = Parallel(n_jobs=N_JOBS)(delayed(cap_tau_table)(X, y, st.index[st.cohort.isin(DESIGNS["rolling"][tc])], m, par) for tc, m in tasks)
    taugrid = pd.concat([t.assign(test_cohort=tc) for (tc, m), t in zip(tasks, tabs)], ignore_index=True)
    taugrid.to_csv(f"{OUT}/up_r3_capacity_tau_grid.csv", index=False)
    chosen, cap_preds = [], {}
    for cap in CAPACITIES:
        for tc in TEST_COHORTS:
            tau_by = {}
            for (tc2, m), t in zip(tasks, tabs):
                if tc2 == tc:
                    tau_by[m], cvr = pick_tau(t, cap)
                    chosen.append({"capacity": cap, "test_cohort": tc, "model": m, "tau": tau_by[m], "cv_alarm_rate_training": cvr})
            tr, te = st.index[st.cohort.isin(DESIGNS["rolling"][tc])], st.index[st.cohort == tc]
            _, p = tcdt.run_policies(X, y, tr, te, par, models=CAP_MODELS, return_predictions=True, seed=1, tau_by_model=tau_by)
            cap_preds[(cap, tc)] = p
    pd.DataFrame(chosen).to_csv(f"{OUT}/up_r3_capacity_tau.csv", index=False)
    caprows, capjobs = [], []
    for cap in CAPACITIES:
        for pn, cohorts in POOLS.items():
            P = {m: pd.concat([cap_preds[(cap, c)][m] for c in cohorts]) for m in CAP_MODELS}
            for m, p in P.items():
                ids = p.index
                caprows.append({"capacity": cap, "pool": pn, "model": m, "n": len(ids), "events": int(y.loc[ids].sum()),
                                **score(y.loc[ids], p.pred, p.stage, last.loc[ids], active.loc[ids])})
            capjobs.append((cap, pn, P))
    pd.DataFrame(caprows).to_csv(f"{OUT}/up_r3_capacity_metrics.csv", index=False)
    cb = Parallel(n_jobs=N_JOBS)(delayed(bootstrap)(next(iter(P.values())).index, y, last, active, P) for _, _, P in capjobs)
    pd.concat([b.assign(capacity=cap, pool=pn) for (cap, pn, _), b in zip(capjobs, cb)], ignore_index=True).to_csv(f"{OUT}/up_r3_capacity_bootstrap.csv", index=False)
    tick("4 workload and capacity", t0)

    # ===== 5. structure and first-split stability ==================================================================
    t0 = time.time()
    scols = ["splits", "tci", "relevant_splits", "questions", "uncovered", "rules", "max_path", "mean_path", "repeated_rules",
             "expanded_splits", "open_defer_cells", "unavailable", "gamma", "ccp_alpha"]
    sm = per_fit[per_fit.model.isin(TREE_MODELS + ("tpt", "tpt_path"))]
    sm[["design", "test_cohort", "train_cohorts", "model"] + [c for c in scols if c in sm.columns]].to_csv(f"{OUT}/up_r3_structure.csv", index=False)
    name = dict(zip(su.subject, su.name_en))
    stab = []
    for tc, trc in DESIGNS["rolling"].items():
        ids = st.index[st.cohort.isin(trc)]
        bb = Parallel(n_jobs=N_JOBS)(delayed(boot_refit)(X, y, ids, PAR, b) for b in range(B_STAB))
        full_root = tcdt.TCDT(par).fit(tcdt.subset(X, ids), y.loc[ids]).root
        f0 = full_root.feature if full_root.kind == "split" else None
        fr = pd.Series([str(b["root"]) for b in bb]).value_counts() / len(bb)
        for v, f in fr.items():
            stab.append({"test_cohort": tc, "train_cohorts": f"{min(trc)}-{max(trc)}", "variable": v, "name": name.get(v, v),
                         "frequency": f, "is_root_of_full_fit": v == str(f0), "refits": len(bb),
                         "median_splits": float(np.median([b["splits"] for b in bb]))})
    pd.DataFrame(stab).to_csv(f"{OUT}/up_r3_root_stability.csv", index=False)
    tick("5 structure and stability", t0)

    # ===== 6. hazard mode out of sample ===========================================================================
    t0 = time.time()
    HZ = ("tcdt_hazard", "km", "pp_tree", "logit_hazard")
    pp = []                                          # person-period predictions of the test students (kept in memory)
    hz_designs = {**{("rolling", tc): (DESIGNS["rolling"][tc], (tc,)) for tc in TEST_COHORTS},
                  ("retrospective", "2017-2019"): (tuple(range(2010, 2017)), TEST_COHORTS)}
    hz_struct = []
    for (d, tc), (trc, tec) in hz_designs.items():
        tr, te = st.index[st.cohort.isin(trc)], st.index[st.cohort.isin(tec)]
        Xtr, Xte = tcdt.subset(X, tr), tcdt.subset(X, te)
        ytr = [s.loc[s.index.intersection(tr)] for s in ys]
        hp = tcdt.hazard_predictions(Xtr, ytr, Xte, par, models=HZ)
        n_filled = {}
        for m in HZ:                   # a test student in a cell without a training continuation has no tree hazard:
            n_filled[m] = 0            # use the training life-table (km) hazard of that interval instead, and count it
            for k in range(4):
                miss = hp[m][k].isna()
                n_filled[m] += int(miss.sum())
                if miss.any():
                    hp[m][k] = hp[m][k].fillna(hp["km"][k])
        hz_struct.append({"design": d, "test_cohort": tc, "tcdt_hazard_splits": hp["_tree"].summary()["splits"], "pp_tree_splits": hp["_pp_tree"].n_splits(),
                          **{f"person_periods_filled_with_km_{m}": n_filled[m] for m in HZ}, "person_periods": int(sum(len(x) for x in Xte))})
        for k in range(1, 5):
            idk = Xte[k - 1].index
            nxt = X[k].index if k < 4 else pd.Index([])
            base = pd.DataFrame({"design": d, "test_cohort": tc, "pid": idk, "cohort": st.loc[idk, "cohort"].to_numpy(), "interval": k,
                                 "event": ys[k - 1].loc[idk].to_numpy(),
                                 "left_without_event": ((ys[k - 1].loc[idk] == 0) & ~idk.isin(nxt)).to_numpy() if k < 4 else np.zeros(len(idk), bool)})
            for m in HZ:
                base[m] = hp[m][k - 1].loc[idk].to_numpy()
            pp.append(base)
    pp = pd.concat(pp, ignore_index=True)
    def brier_tab(df):
        out = {}
        for m in HZ:
            out[m] = tcdt.interval_brier(1 - df[m].to_numpy(), df.event.to_numpy(), np.ones(len(df)), 1.0)
        return out
    hrows, hboot = [], []
    hz_pools = [("rolling", pn, cohorts) for pn, cohorts in POOLS.items()] + [("retrospective", pn, cohorts) for pn, cohorts in POOLS.items()]
    rng = np.random.default_rng(11)
    for d, pn, cohorts in hz_pools:
        df = pp[(pp.design == d) & pp.cohort.isin(cohorts)]
        for k in list(range(1, 5)) + ["all"]:
            dk = df if k == "all" else df[df.interval == k]
            b = brier_tab(dk)
            hrows.append({"design": d, "pool": pn, "interval": k, "at_risk": len(dk), "events": int(dk.event.sum()),
                          "left_without_event_censored_at_end": int(dk.left_without_event.sum()), "observed_hazard": dk.event.mean(),
                          **{f"pred_{m}": dk[m].mean() for m in HZ}, **{f"brier_{m}": b[m] for m in HZ}})
        # bootstrap over students (all their person-periods together)
        g = {pid: idx for pid, idx in df.groupby("pid").indices.items()}
        pids = np.array(list(g))
        arr = {c: df[c].to_numpy() for c in ("event",) + HZ}
        dr = []
        for _ in range(B_BOOT):
            s = rng.choice(len(pids), len(pids), replace=True)
            ix = np.concatenate([g[pids[i]] for i in s])
            ev = arr["event"][ix]
            dr.append({m: float(np.mean((1.0 - ev - (1 - arr[m][ix])) ** 2)) for m in HZ})
        dr = pd.DataFrame(dr)
        full = brier_tab(df)
        for m in HZ:
            hboot.append({"design": d, "pool": pn, "model": m, "brier": full[m], "lo": dr[m].quantile(0.025), "hi": dr[m].quantile(0.975)})
            if m != "tcdt_hazard":
                diff = dr["tcdt_hazard"] - dr[m]
                hboot.append({"design": d, "pool": pn, "model": f"tcdt_hazard_minus_{m}", "brier": full["tcdt_hazard"] - full[m],
                              "lo": diff.quantile(0.025), "hi": diff.quantile(0.975)})
    pd.DataFrame(hrows).to_csv(f"{OUT}/up_r3_hazard_brier_calibration.csv", index=False)
    pd.DataFrame(hboot).to_csv(f"{OUT}/up_r3_hazard_brier_bootstrap.csv", index=False)
    pd.DataFrame(hz_struct).to_csv(f"{OUT}/up_r3_hazard_structure.csv", index=False)
    # binned calibration over all intervals (fixed bins)
    bins = [0, 0.05, 0.10, 0.20, 0.30, 0.50, 1.0001]
    cal_rows = []
    for d, pn, cohorts in hz_pools:
        df = pp[(pp.design == d) & pp.cohort.isin(cohorts)]
        for m in HZ:
            b = pd.cut(df[m], bins, right=False)
            for iv, g in df.groupby(b, observed=True):
                cal_rows.append({"design": d, "pool": pn, "model": m, "bin": str(iv), "n": len(g), "events": int(g.event.sum()),
                                 "mean_predicted": g[m].mean(), "observed": g.event.mean()})
    pd.DataFrame(cal_rows).to_csv(f"{OUT}/up_r3_hazard_calibration_bins.csv", index=False)
    tick("6 hazard", t0)

    # ===== 7. false alarms and students still enrolled at extraction ===================================================
    t0 = time.time()
    fa = []
    def fa_rows(label, p):
        p = p.join(st[["cohort"]])
        f = p[(p.pred == 1) & (y.loc[p.index] == 0)]
        for c, g in list(f.groupby("cohort")) + [("all", f)]:
            s = status.loc[g.index]
            fa.append({"evaluation": label, "cohort": c, "false_alarms": len(g), "still_enrolled_at_extraction": int((s == "still_enrolled").sum()),
                       "degree": int((s == "degree").sum()), "dropout_after_8_enrolled_semesters": int((s == "dropout").sum()),
                       "flagged_at_t1": int((g.stage == 1).sum())})
    fa_rows("retrospective (train 2010-2016)", p_retro["tcdt"])
    fa_rows("rolling", pd.concat([preds["rolling"][c]["tcdt"] for c in TEST_COHORTS]))
    fa_rows("rolling_lag5", pd.concat([preds["rolling_lag5"][c]["tcdt"] for c in TEST_COHORTS]))
    pd.DataFrame(fa).to_csv(f"{OUT}/up_r3_false_alarms.csv", index=False)
    tick("7 false alarms", t0)
    RUNTIME.append({"section": "total", "runtime_s": round(time.time() - T0, 1)})
    pd.DataFrame(RUNTIME).to_csv(f"{OUT}/up_r3_runtimes.csv", index=False)

if __name__ == "__main__":
    main()
