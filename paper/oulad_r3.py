#!/usr/bin/env python3
"""oulad_r3.py -- round-3 robustness analyses of the TCDT on OULAD.

Reuses the data and feature functions of oulad_analysis.py (same archive,
same SHA-256, same registrations, risk sets, features and parameters) and adds
  * information-availability variants (score-free; scores delayed by 7/14/21 d),
  * student-clustered bootstrap, new vs returning students, student-grouped CV,
  * Withdrawn-only / Fail-only endpoints and the entry-population sensitivity,
  * a calendar check of the presentation split and a label-available split,
  * calendar lead time, actionable sensitivity and capacity-matched thresholds,
  * the censoring-aware hazard mode evaluated out of sample (interval Brier),
  * structure measures of all tree policies,
  * the time-penalised tree (run with `tpt` in the 'sklong' environment).

Usage (from the folder that holds this file):
  python oulad_r3.py build      # data and feature cache        (env colabsim)
  python oulad_r3.py holdout    # hold-out analyses              (env colabsim)
  python oulad_r3.py gcv        # student-grouped CV             (env colabsim)
  python oulad_r3.py capacity   # capacity-matched comparison    (env colabsim)
  python oulad_r3.py hazard     # hazard mode out of sample      (env colabsim)
  python oulad_r3.py calendar   # calendar check of the split    (env colabsim)
  python oulad_r3.py tpt        # time-penalised tree            (env sklong)
  python oulad_r3.py report     # figure                         (env colabsim)
Environment: OULAD_CODE (folder with tcdt.py and oulad_analysis.py, default
./TCDT_code), OULAD_DATA (zip cache, default ./oulad_data), R3_OUT (default
./results_r3), R3_JOBS (worker processes, default 6).  tcdt.py is not modified.
"""
from __future__ import annotations
import contextlib, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CODE = Path(os.environ.get("OULAD_CODE", HERE))
REF = Path(os.environ.get("TCDT_REF", HERE / "reference"))      # previous result files (optional)
os.environ.setdefault("OULAD_DATA", str(HERE / "oulad_data"))
sys.path.insert(0, str(CODE))
import tcdt  # noqa: E402

OUT = Path(os.environ.get("R3_OUT", HERE / "results_r3" / "oulad"))
CACHE = OUT / "cache"
N_JOBS = int(os.environ.get("R3_JOBS", "6"))

# ----------------------------------------------------------------------------
# Design, fixed before any test result of this round was looked at
# ----------------------------------------------------------------------------
TIMES = (30, 60, 120, 180)
K = len(TIMES)
TRAIN_PRES, TEST_PRES = ("2013B", "2013J", "2014B"), ("2014J",)
LABEL_AVAILABLE_TRAIN = ("2013B", "2013J")          # split whose labels are available by the first 2014J decision
PAR = dict(alpha=0.05, minsplit=200, minbucket=100, maxdepth=2, tau=0.5)
OLD_MODELS = ("tcdt", "landmark", "filtered", "retro", "stage1", "logit", "forest", "majority")
NEW_MODELS = ("retro_path", "retro_na_path", "survtree")
ALL_MODELS = OLD_MODELS + NEW_MODELS
COMPARATORS = ("landmark", "filtered", "logit", "forest", "stage1", "retro", "retro_path", "retro_na_path",
               "survtree")
VARIANTS = {"full": None, "delay7": 7, "delay14": 14, "delay21": 21, "scorefree": "drop"}
SCORE_FEATURES = ("mean_score",)                    # the only assessment-score feature
N_BOOT, BOOT_SEED = int(os.environ.get("OULAD_R3_BOOT", "1000")), 20261121
DELTAS = (0, 14, 30)                                # intervention delays, days
GCV_FOLDS, GCV_REPEATS, GCV_SEED = 5, int(os.environ.get("OULAD_R3_GCV_REPEATS", "5")), 1
GCV_MODELS = ("tcdt", "landmark", "filtered", "logit", "forest", "stage1", "retro", "retro_path", "survtree",
              "majority")
CAPACITIES = (0.10, 0.20, 0.30)
CAP_MODELS = ("tcdt", "landmark", "filtered", "logit", "forest", "survtree")
CAP_TAUS = tuple(np.round(np.arange(0.10, 0.951, 0.05), 2))
CAP_FOLDS, CAP_SEED = 3, 11
HAZ_MODELS = ("tcdt_hazard", "km", "pp_tree", "logit_hazard")
TPT_GAMMAS, TPT_ALPHAS = (0.0, 0.1, 0.5, 1.0), (0.0, 0.002, 0.005, 0.01)
METRICS = ("accuracy", "sensitivity", "specificity", "precision", "f1", "balanced_accuracy", "timely_sensitivity",
           "ahead_sensitivity", "alarm_rate", "actionable_0", "actionable_14", "actionable_30")
STRUCT = ("splits", "relevant_splits", "questions", "tci", "rules", "max_path", "mean_path", "repeated_rules",
          "expanded_splits", "open_defer_cells", "uncovered", "unavailable")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------
# 1. Data and features (oulad_analysis functions; only the score timing is new)
# ----------------------------------------------------------------------------
def mean_score_delayed(logs, regs, t, delay):
    """Mean score of the submissions whose deadline and submission date are <= t
    and whose score is taken to be known `delay` days after submission:
    date_submitted + delay <= t.  Marking dates are not in OULAD."""
    _, subm, _ = logs
    ids = pd.Index(regs["rid"], name="id")
    s = subm[(subm["deadline"] <= t) & (subm["date_submitted"] <= t) & (subm["date_submitted"] + delay <= t)]
    return s.groupby("rid")["score"].mean().reindex(ids).fillna(0.0).astype(float)


def build():
    import oulad_analysis as oa
    OUT.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    zpath, sha = oa.download()
    assert sha == oa.SHA256
    raw = oa.load(zpath)
    regs_all = oa.registrations(raw)
    assert len(regs_all) == 32593 and len(raw["vle"]) == 10655280
    u = regs_all["date_unregistration"]
    regs = regs_all[~(u <= 0)].reset_index(drop=True)
    logs = oa.prepare_logs(regs, raw["vle"], raw["sa"], raw["ass"])
    F_full = [oa.features_at(logs, regs, t) for t in TIMES]
    feats = {}
    for name, spec in VARIANTS.items():
        if spec is None:
            F = F_full
        elif spec == "drop":
            F = [f.drop(columns=list(SCORE_FEATURES)) for f in F_full]
        else:
            F = []
            for f, t in zip(F_full, TIMES):
                g = f.copy(); g["mean_score"] = mean_score_delayed(logs, regs, t, spec).to_numpy(); F.append(g)
        feats[name] = F
    courses = raw["courses"]
    meta = regs.merge(courses, on=["code_module", "code_presentation"], how="left").set_index("rid")
    meta_all = regs_all.merge(courses, on=["code_module", "code_presentation"], how="left").set_index("rid")
    pd.to_pickle({"feats": feats, "meta": meta, "meta_all": meta_all, "courses": courses, "sha": sha},
                 CACHE / "oulad_r3_cache.pkl")
    # parquet copies for the sklong environment (different pandas)
    for name in VARIANTS:
        for k, f in enumerate(feats[name]):
            f.to_parquet(CACHE / f"F_{name}_t{k + 1}.parquet")
    meta[["id_student", "code_module", "code_presentation", "final_result", "date_unregistration",
          "module_presentation_length"]].to_parquet(CACHE / "meta.parquet")
    log(f"build done in {time.perf_counter() - t0:.0f} s; registrations kept {len(regs)}")


def load_cache():
    return pd.read_pickle(CACHE / "oulad_r3_cache.pkl")


def setup(F, meta, train_pres=TRAIN_PRES, test_pres=TEST_PRES, keep=None):
    """Stage tables, wide table, ids.  keep: optional boolean Series over meta
    (objects to keep, e.g. no Withdrawn for the Fail-only endpoint)."""
    import oulad_analysis as oa
    regs = meta.reset_index()
    if keep is not None:
        regs = regs[keep.loc[regs["rid"]].to_numpy()].reset_index(drop=True)
    X = [F[k].loc[oa.at_risk(regs, t)] for k, t in enumerate(TIMES)]
    ids1 = X[0].index
    W = pd.concat([F[k].loc[ids1].add_suffix(f"@t{k + 1}") for k in range(K)], axis=1)
    pres = meta.loc[ids1, "code_presentation"]
    train_ids, test_ids = ids1[pres.isin(train_pres).to_numpy()], ids1[pres.isin(test_pres).to_numpy()]
    return X, W, train_ids, test_ids


def targets(meta):
    fr = meta["final_result"]
    return {"withdrawn_or_fail": fr.isin(["Withdrawn", "Fail"]).astype(int),
            "withdrawn": (fr == "Withdrawn").astype(int),
            "fail": (fr == "Fail").astype(int)}


def event_time(meta):
    """Calendar event time (days from module start): unregistration day for a
    dated withdrawal; module end (module_presentation_length) for Fail and for a
    withdrawal without date (assumed to have left after the last decision)."""
    u, L = meta["date_unregistration"], meta["module_presentation_length"].astype(float)
    wd = meta["final_result"] == "Withdrawn"
    return pd.Series(np.where(wd & u.notna(), u, L), index=meta.index, dtype=float)


# ----------------------------------------------------------------------------
# 2. Policies with the raw-log retrospective table (as in oulad_analysis.py,
#    extended to the 'missing after departure' variant used by retro_na_path)
# ----------------------------------------------------------------------------
@contextlib.contextmanager
def raw_log_retro(wide):
    original = tcdt.retrospective_table

    def rt(X, fill_new=1.0, missing_after_departure=False):
        R = wide.loc[X[0].index].copy()
        if missing_after_departure:
            for k, xk in enumerate(X, start=1):
                cols = [c for c in R.columns if c.endswith(f"@t{k}")]
                R.loc[~R.index.isin(xk.index), cols] = np.nan
        return R
    tcdt.retrospective_table = rt
    try:
        yield
    finally:
        tcdt.retrospective_table = original


def policies(X, y, train_ids, test_ids, wide, models=ALL_MODELS, tau_by_model=None, seed=0, par=None):
    par = par or tcdt.Params(**PAR)
    with raw_log_retro(wide):
        return tcdt.run_policies(X, y, train_ids, test_ids, par, models=models, seed=seed,
                                 return_predictions=True, tau_by_model=tau_by_model)


# ----------------------------------------------------------------------------
# 3. Metrics with (cluster) bootstrap weights
# ----------------------------------------------------------------------------
def boot_weights(groups, n_boot=N_BOOT, seed=BOOT_SEED):
    """(n_boot, n) multiplicities.  groups = cluster label per object; every
    resample draws as many clusters as there are, with replacement, and takes
    all objects of a drawn cluster.  Row 0 of the returned pair is the point
    estimate (all ones)."""
    codes, uniq = pd.factorize(pd.Series(groups).to_numpy())
    G = len(uniq)
    rng = np.random.default_rng(seed)
    cnt = rng.multinomial(G, np.full(G, 1.0 / G), size=n_boot).astype(np.float32)
    return cnt[:, codes]


def metric_arrays(y, pred, stage, last, evt, Wt):
    """Every metric of METRICS for weights Wt (m, n); returns {metric: array(m)}."""
    y = np.asarray(y).astype(bool); pr = np.asarray(pred).astype(bool)
    st = np.asarray(stage).astype(int); lead_s = np.asarray(last) - st
    lead_d = np.asarray(evt, float) - np.asarray(TIMES, float)[np.clip(st, 1, K) - 1]
    c = lambda a: Wt @ a.astype(np.float32)
    n = Wt.sum(axis=1)
    tp, fp, fn, tn = c(y & pr), c(~y & pr), c(y & ~pr), c(~y & ~pr)
    ev = tp + fn
    with np.errstate(divide="ignore", invalid="ignore"):
        sens, spec = tp / ev, tn / (tn + fp)
        out = {"accuracy": (tp + tn) / n, "sensitivity": sens, "specificity": spec, "precision": tp / (tp + fp),
               "f1": 2 * tp / (2 * tp + fp + fn), "balanced_accuracy": (sens + spec) / 2,
               "timely_sensitivity": c(y & pr & (lead_s >= 0)) / ev, "ahead_sensitivity": c(y & pr & (lead_s >= 1)) / ev,
               "alarm_rate": (tp + fp) / n}
        for d in DELTAS:
            ok = (lead_d > 0) if d == 0 else (lead_d >= d)
            out[f"actionable_{d}"] = c(y & pr & ok) / ev
    return out


def pct(a):
    a = np.asarray(a, float); a = a[~np.isnan(a)]
    return (np.nan, np.nan) if len(a) == 0 else tuple(np.percentile(a, [2.5, 97.5]))


def evaluate(y, last, evt, groups, preds, seed=BOOT_SEED, n_boot=N_BOOT, ref="tcdt", comparators=None, sub=None):
    """Point estimates, 95% percentile intervals and paired differences ref minus
    comparator, the same resamples for all policies.  sub: boolean mask of the
    objects to evaluate (resampling is restricted to them)."""
    idx = np.arange(len(y)) if sub is None else np.flatnonzero(np.asarray(sub))
    g = np.asarray(groups)[idx]
    Wt = np.vstack([np.ones((1, len(idx)), np.float32), boot_weights(g, n_boot, seed)])
    arr = {}
    for name, p in preds.items():
        arr[name] = metric_arrays(np.asarray(y)[idx], p["pred"].to_numpy()[idx], p["stage"].to_numpy()[idx],
                                  np.asarray(last)[idx], np.asarray(evt)[idx], Wt)
    rows = []
    for name, a in arr.items():
        r = {"model": name, "n": len(idx), "events": int(np.asarray(y)[idx].sum())}
        for m in METRICS:
            r[m] = float(a[m][0]); r[m + "_lo"], r[m + "_hi"] = pct(a[m][1:])
        rows.append(r)
    if ref in arr:
        for o in (comparators or [m for m in arr if m != ref]):
            if o not in arr or o == ref:
                continue
            r = {"model": f"{ref}_minus_{o}", "n": len(idx)}
            for m in METRICS:
                d = arr[ref][m] - arr[o][m]
                r[m] = float(d[0]); r[m + "_lo"], r[m + "_hi"] = pct(d[1:])
            rows.append(r)
    return pd.DataFrame(rows)


def structure_rows(res):
    cols = [c for c in STRUCT if c in res.columns]
    return res[["model"] + cols]



# ----------------------------------------------------------------------------
# 4. Hold-out analyses
# ----------------------------------------------------------------------------
def _job(label, F, meta, target, train_pres, keep, models):
    X, W, tr, te = setup(F, meta, train_pres=train_pres, keep=keep)
    y = targets(meta)[target]
    t0 = time.perf_counter()
    res, preds = policies(X, y, tr, te, W, models=models)
    tree = tcdt.TCDT(tcdt.Params(**PAR)).fit(tcdt.subset(X, tr), y.loc[tr]) if label.get("save_tree") else None
    return label, res, preds, tcdt.last_stage_of(tcdt.subset(X, te)), time.perf_counter() - t0, tree


def parallel(jobs, n_jobs=N_JOBS):
    from joblib import Parallel, delayed
    return Parallel(n_jobs=n_jobs)(delayed(f)(*a) for f, a in jobs)


def holdout():
    import oulad_analysis as oa
    c = load_cache(); meta, feats = c["meta"], c["feats"]
    meta_all = c["meta_all"]
    tg = targets(meta); evt = event_time(meta)
    no_wd = meta["final_result"] != "Withdrawn"
    jobs = []
    for v in VARIANTS:
        jobs.append((_job, ({"analysis": "information", "variant": v, "target": "withdrawn_or_fail",
                             "split": "main", "save_tree": v in ("full", "scorefree")},
                            feats[v], meta, "withdrawn_or_fail", TRAIN_PRES, None, ALL_MODELS)))
    for v in ("full", "scorefree"):
        jobs.append((_job, ({"analysis": "endpoint", "variant": v, "target": "withdrawn", "split": "main"},
                            feats[v], meta, "withdrawn", TRAIN_PRES, None, ALL_MODELS)))
        jobs.append((_job, ({"analysis": "endpoint", "variant": v, "target": "fail", "split": "main"},
                            feats[v], meta, "fail", TRAIN_PRES, no_wd, ALL_MODELS)))
        jobs.append((_job, ({"analysis": "label_available_split", "variant": v, "target": "withdrawn_or_fail",
                             "split": "train 2013B+2013J"},
                            feats[v], meta, "withdrawn_or_fail", LABEL_AVAILABLE_TRAIN, None, ALL_MODELS)))
    log(f"{len(jobs)} policy runs")
    out = parallel(jobs)
    runtimes = [{**{k: v for k, v in lab.items() if k != "save_tree"}, "seconds": s} for lab, _, _, _, s, _ in out]

    # ---- A. reproduction of the previous hold-out ---------------------------
    main = next(o for o in out if o[0]["analysis"] == "information" and o[0]["variant"] == "full")
    old_file = REF / "r2" / "oulad_holdout_metrics.csv"
    old = pd.read_csv(old_file, index_col=0) if old_file.exists() else None
    if old is None:
        log("reproduction check skipped: previous oulad_holdout_metrics.csv not found")
    else:
        r_new = main[1].set_index("model")
        cols = ["accuracy", "sensitivity", "specificity", "precision", "f1", "balanced_accuracy", "timely_sensitivity",
                "ahead_sensitivity", "splits", "relevant_splits", "tci", "questions"] + \
               [f"events_flagged_t{k}" for k in range(1, K + 1)] + [f"false_alarms_t{k}" for k in range(1, K + 1)]
        rep = []
        for m in OLD_MODELS:
            for cc in cols:
                a, b = old.loc[m, cc], r_new.loc[m, cc]
                if pd.isna(a) and pd.isna(b):
                    continue
                rep.append({"model": m, "metric": cc, "previous": a, "round3": b, "abs_diff": abs(float(a) - float(b))})
        rep = pd.DataFrame(rep)
        rep.to_csv(OUT / "oulad_r3_reproduction.csv", index=False)
        log(f"reproduction: max abs diff {rep['abs_diff'].max():.3g} over {len(rep)} values")

    # ---- B-G. evaluation ------------------------------------------------------
    stu_train = set(meta.loc[next(o for o in out if o[0]["variant"] == "full")[3].index.difference([]), "id_student"]) \
        if False else None
    X0, _, tr0, te0 = setup(feats["full"], meta)
    stu_train = set(meta.loc[tr0, "id_student"])
    allres, struct, lead_rows, trees = [], [], [], {}
    for lab, res, preds, last_te, sec, tree in out:
        target = lab["target"]
        te = last_te.index
        yte = tg[target].loc[te].to_numpy()
        g = meta.loc[te, "id_student"].to_numpy()
        e = evt.loc[te].to_numpy()
        base = {k: v for k, v in lab.items() if k != "save_tree"}
        ev = evaluate(yte, last_te.to_numpy(), e, g, preds, comparators=COMPARATORS)
        allres.append(ev.assign(**base, bootstrap="student_clustered", subgroup="all"))
        if lab["analysis"] == "information" and lab["variant"] == "full":
            ev_r = evaluate(yte, last_te.to_numpy(), e, te.to_numpy(), preds, comparators=COMPARATORS)
            allres.append(ev_r.assign(**base, bootstrap="registration", subgroup="all"))
        if lab["analysis"] == "information" and lab["variant"] in ("full", "scorefree"):
            ret = np.isin(g, list(stu_train))
            for sg, mask in (("new_students", ~ret), ("returning_students", ret)):
                ev_s = evaluate(yte, last_te.to_numpy(), e, g, preds, comparators=COMPARATORS, sub=mask)
                allres.append(ev_s.assign(**base, bootstrap="student_clustered", subgroup=sg))
        # entry population: registrations withdrawn in days 1..t_1 count as missed events
        if target in ("withdrawn_or_fail", "withdrawn") and lab["split"] == "main" and \
                lab["variant"] in ("full", "scorefree"):
            ma = meta_all
            pre = ma.index[(ma["code_presentation"].isin(TEST_PRES)) & (ma["date_unregistration"] > 0)
                           & (ma["date_unregistration"] <= TIMES[0])]
            n_pre = len(pre)
            y2 = np.concatenate([yte, np.ones(n_pre, int)])
            l2 = np.concatenate([last_te.to_numpy(), np.zeros(n_pre, int)])
            e2 = np.concatenate([e, ma.loc[pre, "date_unregistration"].to_numpy(float)])
            g2 = np.concatenate([g, ma.loc[pre, "id_student"].to_numpy()])
            p2 = {m: pd.DataFrame({"pred": np.concatenate([p["pred"].to_numpy(), np.zeros(n_pre, int)]),
                                   "stage": np.concatenate([p["stage"].to_numpy(), np.ones(n_pre, int)])})
                  for m, p in preds.items()}
            ev_e = evaluate(y2, l2, e2, g2, p2, comparators=COMPARATORS)
            allres.append(ev_e.assign(**base, bootstrap="student_clustered", subgroup=f"entry_population(+{n_pre})"))
        s = structure_rows(res).assign(**base)
        struct.append(s)
        for m, p in preds.items():                      # cross-check of the vectorised lead-time metrics
            lt = tcdt.lead_time_metrics(yte, p["pred"].to_numpy(), p["stage"].to_numpy(), e, TIMES, DELTAS)
            row = ev[ev["model"] == m].iloc[0]
            for d in DELTAS:
                assert abs(lt[f"actionable_{d:g}"] - row[f"actionable_{d}"]) < 1e-6, (m, d)
            lead_rows.append({**base, "model": m, **lt})
        if tree is not None:
            trees[lab["variant"]] = tree
    allres = pd.concat(allres, ignore_index=True)
    front = ["analysis", "variant", "target", "split", "subgroup", "bootstrap", "model", "n", "events"]
    allres = allres[front + [c for c in allres.columns if c not in front]]
    allres.to_csv(OUT / "oulad_r3_holdout.csv", index=False)
    pd.concat(struct, ignore_index=True).to_csv(OUT / "oulad_r3_structure.csv", index=False)
    pd.DataFrame(lead_rows).to_csv(OUT / "oulad_r3_leadtime.csv", index=False)
    pd.DataFrame(runtimes).to_csv(OUT / "oulad_r3_runtimes_holdout.csv", index=False)
    for v, tree in trees.items():
        (OUT / f"oulad_r3_tree_{v}.txt").write_text(
            f"# TCDT warning mode, OULAD, variant {v}; summary {tree.summary()}\n" + tree.to_text(fmt=oa.rule_text) + "\n")
    # population counts used in the note
    te_all = meta_all[meta_all["code_presentation"].isin(TEST_PRES)]
    g_te = meta.loc[te0, "id_student"]
    pop = {"test_registrations_at_risk_day30": len(te0), "test_students": int(g_te.nunique()),
           "test_students_with_several_test_registrations": int((g_te.value_counts() > 1).sum()),
           "test_registrations_of_returning_students": int(g_te.isin(stu_train).sum()),
           "test_registrations_of_new_students": int((~g_te.isin(stu_train)).sum()),
           "test_withdrawn_day1_to_30": int(((te_all["date_unregistration"] > 0) & (te_all["date_unregistration"] <= 30)).sum()),
           "test_withdrawn_without_date": int(((meta.loc[te0, "final_result"] == "Withdrawn")
                                               & meta.loc[te0, "date_unregistration"].isna()).sum()),
           "train_registrations_at_risk_day30": len(tr0), "train_students": int(meta.loc[tr0, "id_student"].nunique()),
           "test_events_withdrawn_or_fail": int(tg["withdrawn_or_fail"].loc[te0].sum()),
           "test_events_withdrawn": int(tg["withdrawn"].loc[te0].sum()),
           "test_events_fail": int(tg["fail"].loc[te0].sum())}
    pd.Series(pop, name="value").rename_axis("quantity").to_csv(OUT / "oulad_r3_population.csv")
    log("holdout written; " + json.dumps(pop))



# ----------------------------------------------------------------------------
# 5. Student-grouped cross-validation on the training presentations
# ----------------------------------------------------------------------------
def _gcv_job(variant, r, F, meta, models):
    X, W, tr, _ = setup(F, meta)
    Xtr = tcdt.subset(X, tr)
    Wtr = W.loc[tr]
    y = targets(meta)["withdrawn_or_fail"]
    evt = event_time(meta)
    stu = meta.loc[tr, "id_student"]
    rng = np.random.default_rng(GCV_SEED + r)
    perm = rng.permutation(np.sort(stu.unique()))
    fold_of = pd.Series(np.concatenate([np.full(len(f), i) for i, f in enumerate(np.array_split(perm, GCV_FOLDS))]),
                        index=perm)
    fold = fold_of.loc[stu.to_numpy()].to_numpy()
    pooled, struct = {}, []
    t0 = time.perf_counter()
    for f in range(GCV_FOLDS):
        a, b = tr[fold != f], tr[fold == f]
        res, preds = policies(Xtr, y, a, b, Wtr, models=models, seed=GCV_SEED + r)
        for m, p in preds.items():
            pooled.setdefault(m, []).append(p)
        struct.append(structure_rows(res).assign(fold=f))
    last = tcdt.last_stage_of(Xtr)
    rows = []
    one = np.ones((1, len(tr)), np.float32)
    for m, parts in pooled.items():
        p = pd.concat(parts).loc[tr]
        a = metric_arrays(y.loc[tr].to_numpy(), p["pred"].to_numpy(), p["stage"].to_numpy(), last.loc[tr].to_numpy(),
                          evt.loc[tr].to_numpy(), one)
        rows.append({"variant": variant, "repeat": r, "model": m, **{k: float(v[0]) for k, v in a.items()}})
    st = pd.concat(struct).groupby("model").mean(numeric_only=True).drop(columns="fold").reset_index()
    return pd.DataFrame(rows), st.assign(variant=variant, repeat=r), time.perf_counter() - t0


def gcv():
    c = load_cache()
    jobs = [(_gcv_job, (v, r, c["feats"][v], c["meta"], GCV_MODELS)) for v in ("full", "scorefree")
            for r in range(GCV_REPEATS)]
    out = parallel(jobs, n_jobs=min(N_JOBS, len(jobs)))
    cv = pd.concat([o[0] for o in out], ignore_index=True)
    st = pd.concat([o[1] for o in out], ignore_index=True)
    cv.to_csv(OUT / "oulad_r3_gcv_repeats.csv", index=False)
    summ = []
    for v, d in cv.groupby("variant"):
        piv = {m: d[d["model"] == m].set_index("repeat") for m in d["model"].unique()}
        for m, x in piv.items():
            r = {"variant": v, "model": m}
            for k in METRICS:
                r[k], r[k + "_sd"] = x[k].mean(), x[k].std(ddof=1)
                r[k + "_p2.5"], r[k + "_p97.5"] = np.percentile(x[k], [2.5, 97.5])
            summ.append(r)
        for m in piv:
            if m == "tcdt":
                continue
            r = {"variant": v, "model": f"tcdt_minus_{m}"}
            for k in METRICS:
                dd = piv["tcdt"][k] - piv[m][k]
                r[k], r[k + "_sd"] = dd.mean(), dd.std(ddof=1)
                r[k + "_p2.5"], r[k + "_p97.5"] = np.percentile(dd, [2.5, 97.5])
            summ.append(r)
    summ = pd.DataFrame(summ)
    # registration-level stratified CV of the paper, for comparison
    old_file = REF / "r2" / "oulad_cv_metrics.csv"
    old = pd.read_csv(old_file) if old_file.exists() else pd.DataFrame({"repeat": [], "model": []})
    oldm = old[old["repeat"] == "mean"].set_index("model")
    for k in ("accuracy", "sensitivity", "specificity", "precision", "timely_sensitivity"):
        summ[f"{k}_stratified_cv_paper"] = np.where(summ["variant"] == "full", summ["model"].map(oldm[k]), np.nan) \
            if k in oldm.columns else np.nan          # the paper's CV used all features
    summ.to_csv(OUT / "oulad_r3_gcv_summary.csv", index=False)
    st.groupby(["variant", "model"]).mean(numeric_only=True).drop(columns="repeat").reset_index().to_csv(
        OUT / "oulad_r3_gcv_structure.csv", index=False)
    pd.DataFrame([{"job": f"{v} repeat {r}", "seconds": o[2]} for (f, (v, r, *_)), o in zip(jobs, out)]).to_csv(
        OUT / "oulad_r3_runtimes_gcv.csv", index=False)
    log("gcv written")


# ----------------------------------------------------------------------------
# 6. Capacity-matched comparison
# ----------------------------------------------------------------------------
def _cap_job(model, F, meta, taus):
    X, W, tr, _ = setup(F, meta)
    y = targets(meta)["withdrawn_or_fail"]
    t0 = time.perf_counter()
    _, tab = tcdt.choose_tau_for_capacity(X, y, tr, model, CAPACITIES[0], list(taus), tcdt.Params(**PAR),
                                          folds=CAP_FOLDS, seed=CAP_SEED)
    return model, tab, time.perf_counter() - t0


def _pick(tab, capacity):
    """The rule of tcdt.choose_tau_for_capacity applied to its returned table
    (sorted by tau, so ties go to the smaller tau as in the function)."""
    tab = tab.sort_values("tau").reset_index(drop=True)
    j = int(np.argmin(np.abs(tab["cv_alarm_rate"].to_numpy() - capacity) + 1e-9 * np.arange(len(tab))))
    return float(tab["tau"].iloc[j])


def _cap_search(taus, tag):
    c = load_cache(); meta = c["meta"]; F = c["feats"]["full"]
    out = parallel([(_cap_job, (m, F, meta, taus)) for m in CAP_MODELS], n_jobs=min(N_JOBS, len(CAP_MODELS)))
    tabs = pd.concat([o[1].assign(grid=tag) for o in out], ignore_index=True)
    rt = pd.DataFrame([{"model": m, "grid": tag, "n_taus": len(taus), "seconds_tau_search": s} for m, _, s in out])
    return tabs, rt


def capacity():
    """Grid CAP_TAUS (0.10..0.95)."""
    tabs, rt = _cap_search(CAP_TAUS, "base")
    tabs.to_csv(OUT / "oulad_r3_capacity_tau_grid.csv", index=False)
    rt.to_csv(OUT / "oulad_r3_runtimes_capacity.csv", index=False)
    capacity_eval()


CAP_TAUS_EXTRA = (0.96, 0.97, 0.98, 0.99)


def capacity_extend():
    """Added after the base grid: its largest tau (0.95) left the training-CV
    alarm rate of most policies above the 10% target (seen in the training-only
    CV table).  Same folds and seed; the tables are merged."""
    tabs, rt = _cap_search(CAP_TAUS_EXTRA, "extension")
    base = pd.read_csv(OUT / "oulad_r3_capacity_tau_grid.csv")
    base = base[base["grid"] == "base"] if "grid" in base.columns else base.assign(grid="base")
    pd.concat([base, tabs], ignore_index=True).to_csv(OUT / "oulad_r3_capacity_tau_grid.csv", index=False)
    rb = pd.read_csv(OUT / "oulad_r3_runtimes_capacity.csv")
    if "grid" not in rb.columns:
        rb = rb.assign(grid="base", n_taus=len(CAP_TAUS))
    pd.concat([rb[rb["grid"] == "base"], rt], ignore_index=True).to_csv(OUT / "oulad_r3_runtimes_capacity.csv",
                                                                         index=False)
    capacity_eval()


def capacity_eval():
    c = load_cache(); meta = c["meta"]; F = c["feats"]["full"]
    tabs = pd.read_csv(OUT / "oulad_r3_capacity_tau_grid.csv")
    X, W, tr, te = setup(F, meta)
    y = targets(meta)["withdrawn_or_fail"]; evt = event_time(meta)
    rows, lead = [], []
    for cap in CAPACITIES:
        taus = {m: _pick(tabs[tabs["model"] == m], cap) for m in CAP_MODELS}
        res, preds = policies(X, y, tr, te, W, models=CAP_MODELS, tau_by_model=taus)
        last_te = tcdt.last_stage_of(tcdt.subset(X, te))
        ev = evaluate(y.loc[te].to_numpy(), last_te.to_numpy(), evt.loc[te].to_numpy(),
                      meta.loc[te, "id_student"].to_numpy(), preds, comparators=CAP_MODELS[1:])
        ev["tau"] = ev["model"].map(taus)
        ev["cv_alarm_rate_train"] = [float(tabs[(tabs["model"] == m) & (np.isclose(tabs["tau"], taus[m]))]
                                           ["cv_alarm_rate"].iloc[0]) if m in taus else np.nan for m in ev["model"]]
        rows.append(ev.assign(capacity=cap))
        for m, p in preds.items():
            lt = tcdt.lead_time_metrics(y.loc[te].to_numpy(), p["pred"].to_numpy(), p["stage"].to_numpy(),
                                        evt.loc[te].to_numpy(), TIMES, DELTAS)
            lead.append({"capacity": cap, "model": m, "tau": taus[m], **lt})
    out_df = pd.concat(rows, ignore_index=True)
    out_df = out_df[["capacity", "model", "tau", "cv_alarm_rate_train"] +
                    [c_ for c_ in out_df.columns if c_ not in ("capacity", "model", "tau", "cv_alarm_rate_train")]]
    out_df.to_csv(OUT / "oulad_r3_capacity.csv", index=False)
    pd.DataFrame(lead).to_csv(OUT / "oulad_r3_capacity_leadtime.csv", index=False)
    log("capacity written")


def _op_job(tau, F, meta):
    X, W, tr, te = setup(F, meta)
    y = targets(meta)["withdrawn_or_fail"]; evt = event_time(meta)
    res, preds = policies(X, y, tr, te, W, models=CAP_MODELS, tau_by_model={m: tau for m in CAP_MODELS})
    last_te = tcdt.last_stage_of(tcdt.subset(X, te))
    one = np.ones((1, len(te)), np.float32)
    rows = []
    for m, p in preds.items():
        a = metric_arrays(y.loc[te].to_numpy(), p["pred"].to_numpy(), p["stage"].to_numpy(), last_te.to_numpy(),
                          evt.loc[te].to_numpy(), one)
        rows.append({"tau": tau, "model": m, **{k: float(v[0]) for k, v in a.items()}})
    return pd.DataFrame(rows)


def operating():
    """Hold-out operating curves over the whole tau grid (display only; nothing
    is selected on them)."""
    c = load_cache()
    taus = sorted(set(CAP_TAUS) | set(CAP_TAUS_EXTRA) | {0.5})
    out = parallel([(_op_job, (t, c["feats"]["full"], c["meta"])) for t in taus])
    pd.concat(out, ignore_index=True).to_csv(OUT / "oulad_r3_operating_curves.csv", index=False)
    log("operating curves written")


def operating_summary():
    """Linear interpolation of each hold-out operating curve at fixed alarm
    rates (descriptive; NaN outside the range a policy reaches)."""
    op = pd.read_csv(OUT / "oulad_r3_operating_curves.csv")
    out = []
    for m, d in op.groupby("model"):
        d = d.sort_values("alarm_rate").drop_duplicates("alarm_rate")
        r = {"model": m, "alarm_rate_min": d["alarm_rate"].min(), "alarm_rate_max": d["alarm_rate"].max(),
             "distinct_operating_points": len(d)}
        for a in (0.1, 0.2, 0.3, 0.4):
            ok = d["alarm_rate"].min() <= a <= d["alarm_rate"].max()
            for k in ("actionable_14", "precision", "timely_sensitivity"):
                r[f"{k}_at_{a:g}"] = float(np.interp(a, d["alarm_rate"], d[k])) if ok else np.nan
        out.append(r)
    pd.DataFrame(out).to_csv(OUT / "oulad_r3_operating_interpolated.csv", index=False)
    log("operating summary\n" + pd.DataFrame(out).round(3).to_string())


# ----------------------------------------------------------------------------
# 7. Hazard mode out of sample
# ----------------------------------------------------------------------------
def hazard():
    import oulad_analysis as oa
    c = load_cache(); meta = c["meta"]; F = c["feats"]["full"]
    X, W, tr, te = setup(F, meta)
    regs = meta.reset_index()
    yh = oa.hazard_targets(regs, X)                     # withdrawal in (t_k, t_k+1]; Fail survives
    u = meta["date_unregistration"]
    end = float(max(meta["module_presentation_length"].max(), u.max()))
    L = [TIMES[k + 1] - TIMES[k] for k in range(K - 1)] + [end - TIMES[-1]]
    tim = []
    for k in range(K):
        ids = X[k].index
        tk = pd.Series(float(L[k]), index=ids)
        e = yh[k].loc[ids] == 1
        tk[e] = u.loc[ids][e] - TIMES[k]
        assert (tk > 0).all() and (tk <= L[k]).all()
        tim.append(tk)
    Xtr, Xte = tcdt.subset(X, tr), tcdt.subset(X, te)
    ytr = [s.loc[x.index] for s, x in zip(yh, Xtr)]
    yte = [s.loc[x.index] for s, x in zip(yh, Xte)]
    ttr = [s.loc[x.index] for s, x in zip(tim, Xtr)]
    tte = [s.loc[x.index] for s, x in zip(tim, Xte)]
    par = tcdt.Params(**PAR)
    t0 = time.perf_counter()
    H = tcdt.hazard_predictions(Xtr, ytr, Xte, par, time_tr=ttr, interval_length=L, models=HAZ_MODELS)
    H0 = tcdt.hazard_predictions(Xtr, ytr, Xte, par, models=("tcdt_hazard",))      # grid-aligned, as in the paper
    sec = time.perf_counter() - t0
    preds = {m: H[m] for m in HAZ_MODELS}
    preds["tcdt_hazard_no_time"] = H0["tcdt_hazard"]
    # Brier per interval (interval_brier; no censoring inside the intervals, so IPCW weights are 1)
    rows = []
    g_all, se_all = [], {m: [] for m in preds}
    for k in range(K):
        ids = Xte[k].index
        ev, tt = yte[k].loc[ids].to_numpy(bool), tte[k].loc[ids].to_numpy()
        for m, hs in preds.items():
            h = hs[k].loc[ids].to_numpy(float)
            b = tcdt.interval_brier(1 - h, ev, tt, L[k])
            b_plain = float(np.mean(((~ev).astype(float) - (1 - h)) ** 2))
            assert abs(b - b_plain) < 1e-12
            rows.append({"interval": f"({TIMES[k]}, {TIMES[k + 1] if k + 1 < K else 'end'}]", "stage": k + 1,
                         "model": m, "n_test": len(ids), "events_test": int(ev.sum()), "brier": b,
                         "mean_predicted_hazard": float(np.nanmean(h)), "observed_hazard": float(ev.mean()),
                         "missing_predictions": int(np.isnan(h).sum())})
            se_all[m].append(((~ev).astype(float) - (1 - h)) ** 2)
        g_all.append(meta.loc[ids, "id_student"].to_numpy())
    tab = pd.DataFrame(rows)
    km_b = tab[tab["model"] == "km"].set_index("stage")["brier"]
    tab["brier_skill_vs_km"] = 1 - tab["brier"] / tab["stage"].map(km_b)
    # pooled over all person-intervals, student-clustered bootstrap, paired differences
    g = np.concatenate(g_all)
    Wt = np.vstack([np.ones((1, len(g)), np.float32), boot_weights(g)])
    n = Wt.sum(axis=1)
    pooled = {m: (Wt @ np.concatenate(v).astype(np.float32)) / n for m, v in se_all.items()}
    prow = []
    for m, a in pooled.items():
        lo, hi = pct(a[1:])
        prow.append({"model": m, "brier_pooled": float(a[0]), "lo": lo, "hi": hi,
                     "skill_vs_km": float(1 - a[0] / pooled["km"][0])})
    for o in ("km", "pp_tree", "logit_hazard", "tcdt_hazard_no_time"):
        d = pooled["tcdt_hazard"] - pooled[o]
        lo, hi = pct(d[1:])
        prow.append({"model": f"tcdt_hazard_minus_{o}", "brier_pooled": float(d[0]), "lo": lo, "hi": hi})
    tab.to_csv(OUT / "oulad_r3_hazard_brier.csv", index=False)
    pd.DataFrame(prow).to_csv(OUT / "oulad_r3_hazard_brier_pooled.csv", index=False)
    t = H["_tree"]
    (OUT / "oulad_r3_hazard_tree.txt").write_text(
        f"# TCDT hazard mode with withdrawal days (log-rank splits, KM leaf hazards); interval lengths {L}\n"
        f"# summary {t.summary()}; pp_tree splits {H['_pp_tree'].n_splits()}; fit time {sec:.1f} s\n"
        + t.to_text(fmt=oa.rule_text) + "\n")
    log("hazard written\n" + pd.DataFrame(prow).round(5).to_string())


# ----------------------------------------------------------------------------
# 8. Calendar check of the presentation split
# ----------------------------------------------------------------------------
START = {"B": (2, 1), "J": (10, 1)}                  # assumed start: 1 February (B), 1 October (J)


def calendar():
    c = load_cache(); cr = c["courses"].copy()
    cr["year"] = cr["code_presentation"].str[:4].astype(int)
    cr["start"] = [pd.Timestamp(y, *START[p[-1]]) for y, p in zip(cr["year"], cr["code_presentation"])]
    cr["end"] = cr["start"] + pd.to_timedelta(cr["module_presentation_length"], unit="D")
    te = cr[cr["code_presentation"].isin(TEST_PRES)]
    first = te["start"].min() + pd.Timedelta(days=TIMES[0])
    dec = {f"2014J day {t}": te["start"].min() + pd.Timedelta(days=t) for t in TIMES}
    rows = []
    for _, r in cr[cr["code_presentation"].isin(TRAIN_PRES)].sort_values(["code_presentation", "code_module"]).iterrows():
        rows.append({"code_module": r["code_module"], "code_presentation": r["code_presentation"],
                     "length_days": int(r["module_presentation_length"]), "assumed_start": r["start"].date(),
                     "assumed_end_labels_complete": r["end"].date(),
                     "days_from_label_end_to_first_2014J_decision": int((first - r["end"]).days),
                     "first_2014J_decision_time_after_label_end": next(
                         (k for k, d in dec.items() if d >= r["end"]), "none")})
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "oulad_r3_calendar.csv", index=False)
    log("calendar\n" + tab.to_string() + "\n" + json.dumps({k: str(v.date()) for k, v in dec.items()}))



# ----------------------------------------------------------------------------
# 9. Time-penalised tree (Valla 2024) -- run in the 'sklong' environment
# ----------------------------------------------------------------------------
def tpt():
    import warnings
    warnings.filterwarnings("ignore")
    meta = pd.read_parquet(CACHE / "meta.parquet")
    evt = event_time(meta)
    y = targets(meta)["withdrawn_or_fail"]
    par = tcdt.Params(**PAR)
    allres, grids, struct, rt = [], [], [], []
    for v in VARIANTS:
        F = [pd.read_parquet(CACHE / f"F_{v}_t{k + 1}.parquet") for k in range(K)]
        X, W, tr, te = setup(F, meta)
        t0 = time.perf_counter()
        with raw_log_retro(W):
            res, preds, grid, root = tcdt.run_tpt(X, y, tr, te, par, gammas=TPT_GAMMAS, ccp_alphas=TPT_ALPHAS,
                                                  folds=5, seed=0, return_predictions=True)
        sec = time.perf_counter() - t0
        res_t, preds_t = policies(X, y, tr, te, W, models=("tcdt",))     # same TCDT, for paired differences
        preds = {"tcdt": preds_t["tcdt"], **preds}
        last_te = tcdt.last_stage_of(tcdt.subset(X, te))
        ev = evaluate(y.loc[te].to_numpy(), last_te.to_numpy(), evt.loc[te].to_numpy(),
                      meta.loc[te, "id_student"].to_numpy(), preds, comparators=("tpt", "tpt_path"))
        allres.append(ev.assign(variant=v))
        grids.append(grid.assign(variant=v))
        st = tcdt.structure_cascade([root], par.tau)
        struct.append({"variant": v, "model": "tpt", **res.set_index("model").loc["tpt", ["splits", "tci", "gamma",
                                                                                           "ccp_alpha"]].to_dict(),
                       **st, "unavailable_tpt_path": float(res.set_index("model").loc["tpt_path", "unavailable"])})
        rt.append({"variant": v, "seconds_tpt_cv_and_fit": sec})
        log(f"tpt {v}: gamma {res['gamma'].iloc[0]}, ccp_alpha {res['ccp_alpha'].iloc[0]}, {sec:.0f} s; "
            f"tcdt accuracy check {float(res_t['accuracy'].iloc[0]):.4f}")
    pd.concat(allres, ignore_index=True).to_csv(OUT / "oulad_r3_tpt_holdout.csv", index=False)
    pd.concat(grids, ignore_index=True).to_csv(OUT / "oulad_r3_tpt_cv_grid.csv", index=False)
    pd.DataFrame(struct).to_csv(OUT / "oulad_r3_tpt_structure.csv", index=False)
    pd.DataFrame(rt).to_csv(OUT / "oulad_r3_runtimes_tpt.csv", index=False)



# ----------------------------------------------------------------------------
# 4b. Endpoints with the prevalence threshold (added after the tau = 0.5 run of
#     the Withdrawn-only endpoint gave almost no alarms; the threshold is the
#     training event rate at day 30, computed on training data only)
# ----------------------------------------------------------------------------
def _prev_job(v, target, F, meta, keep):
    X, W, tr, te = setup(F, meta, keep=keep)
    y = targets(meta)[target]
    tau = float(y.loc[tr].mean())
    res, preds = policies(X, y, tr, te, W, models=ALL_MODELS, tau_by_model={m: tau for m in ALL_MODELS})
    return v, target, tau, res, preds, tcdt.last_stage_of(tcdt.subset(X, te))


def endpoints_prev():
    c = load_cache(); meta, feats = c["meta"], c["feats"]
    no_wd = meta["final_result"] != "Withdrawn"
    jobs = [(_prev_job, (v, t, feats[v], meta, no_wd if t == "fail" else None))
            for v in ("full", "scorefree") for t in ("withdrawn", "fail")]
    out = parallel(jobs, n_jobs=4)
    tg, evt = targets(meta), event_time(meta)
    rows, struct = [], []
    for v, t, tau, res, preds, last_te in out:
        te = last_te.index
        ev = evaluate(tg[t].loc[te].to_numpy(), last_te.to_numpy(), evt.loc[te].to_numpy(),
                      meta.loc[te, "id_student"].to_numpy(), preds, comparators=COMPARATORS)
        rows.append(ev.assign(variant=v, target=t, tau=tau))
        struct.append(structure_rows(res).assign(variant=v, target=t, tau=tau))
    pd.concat(rows, ignore_index=True).to_csv(OUT / "oulad_r3_endpoints_prevtau.csv", index=False)
    pd.concat(struct, ignore_index=True).to_csv(OUT / "oulad_r3_endpoints_prevtau_structure.csv", index=False)
    log("endpoints_prev written; taus " + str([(v, t, round(tau, 4)) for v, t, tau, *_ in out]))



# ----------------------------------------------------------------------------
# 10. Figure
# ----------------------------------------------------------------------------
COLORS = {"tcdt": "#0072B2", "landmark": "#56B4E9", "filtered": "#1b7837", "logit": "#009E73", "forest": "#7A5195",
          "retro": "#E69F00", "retro_path": "#E69F00", "survtree": "#CC79A7", "tpt_path": "#666666"}
MARKERS = {"tcdt": "o", "landmark": "s", "filtered": "^", "logit": "D", "forest": "v", "survtree": "P",
           "retro_path": "X", "tpt_path": "*"}
LABELS = {"tcdt": "TCDT", "landmark": "landmark", "filtered": "filtered", "logit": "logistic", "forest": "forest",
          "survtree": "survival tree", "retro_path": "retro. (online)", "tpt_path": "TpT (online)"}
VLAB = {"full": "all features", "delay7": "scores +7 d", "delay14": "scores +14 d", "delay21": "scores +21 d",
        "scorefree": "no scores"}


def report():
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    import oulad_analysis as oa
    oa.figure_style()
    mpl.rcParams.update({"xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "font.size": 8,
                         "axes.labelsize": 8, "axes.titlesize": 8})
    h = pd.read_csv(OUT / "oulad_r3_holdout.csv")
    h = h[(h["analysis"] == "information") & (h["subgroup"] == "all") & (h["bootstrap"] == "student_clustered")]
    comps = ["landmark", "filtered", "logit", "forest", "survtree"]
    order = ["full", "delay7", "delay14", "delay21", "scorefree"]
    fig = plt.figure(figsize=(4.76, 4.7))
    gs0 = fig.add_gridspec(2, 1, height_ratios=[1.15, 1], hspace=0.62)
    gt = gs0[0].subgridspec(1, 2, wspace=0.08)
    gb = gs0[1].subgridspec(1, 2, wspace=0.42)
    axa, axb = fig.add_subplot(gt[0, 0]), fig.add_subplot(gt[0, 1])
    yb = np.arange(len(order))[::-1]
    off = np.linspace(-0.3, 0.3, len(comps))
    for ax, met, ttl in ((axa, "accuracy", "Accuracy"), (axb, "timely_sensitivity", "Timely sensitivity")):
        ax.axvline(0, color="#999999", lw=0.6, zorder=1)
        for j, cmp in enumerate(comps):
            d = h[h["model"] == f"tcdt_minus_{cmp}"].set_index("variant").loc[order]
            ax.errorbar(d[met], yb + off[j], xerr=[d[met] - d[met + "_lo"], d[met + "_hi"] - d[met]], fmt=MARKERS[cmp],
                        ms=3, color=COLORS[cmp], elinewidth=0.8, capsize=0, label=LABELS[cmp], zorder=3)
        ax.set_title(ttl)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_xlabel("TCDT minus comparator")
        ax.tick_params(axis="y", length=0)
    axa.set_yticks(yb, [VLAB[v] for v in order]); axb.set_yticks(yb, [])
    axa.legend(ncol=5, loc="lower left", bbox_to_anchor=(0.0, 1.13), handletextpad=0.2, columnspacing=0.9,
               borderaxespad=0.0)
    oa.panel_letter(axa, "a", dx=-0.40, dy=1.02); oa.panel_letter(axb, "b", dx=-0.02, dy=1.02)
    axc, axd = fig.add_subplot(gb[0, 0]), fig.add_subplot(gb[0, 1])
    op = pd.read_csv(OUT / "oulad_r3_operating_curves.csv")
    for m in CAP_MODELS:
        d = op[op["model"] == m].sort_values("tau", ascending=False)
        axc.plot(d["alarm_rate"], d["actionable_14"], "-", lw=0.8, color=COLORS[m], label=LABELS[m],
                 zorder=4 if m == "tcdt" else 3)
        p5 = d[np.isclose(d["tau"], 0.5)]
        axc.plot(p5["alarm_rate"], p5["actionable_14"], MARKERS[m], ms=3.5, color=COLORS[m], zorder=5)
    axc.set_xlim(0, 0.8); axc.set_ylim(0, 0.9)
    axc.set_xlabel("Hold-out alarm rate")
    axc.set_ylabel("Flagged $\\geq$14 d ahead")
    axc.set_title("Operating curves over $\\tau$")
    axc.legend(loc="lower right", handlelength=1.0, borderaxespad=0.1, labelspacing=0.25)
    oa.panel_letter(axc, "c", dx=-0.30, dy=1.08)
    b = pd.read_csv(OUT / "oulad_r3_hazard_brier.csv")
    hm = [("tcdt_hazard", "tcdt", "TCDT hazard"), ("pp_tree", "landmark", "person-period tree"),
          ("logit_hazard", "logit", "logistic hazard")]
    xs = np.arange(K)
    for j, (m, ck, lab) in enumerate(hm):
        d = b[b["model"] == m].sort_values("stage")
        axd.bar(xs + (j - 1) * 0.26, d["brier_skill_vs_km"], width=0.24, color=COLORS[ck], label=lab)
    axd.axhline(0, color="#999999", lw=0.6)
    axd.set_xticks(xs, ["30-60", "60-120", "120-180", "180-end"], rotation=25, ha="right", rotation_mode="anchor")
    axd.set_xlabel("Withdrawal interval (days)")
    axd.set_ylabel("Brier skill vs KM")
    axd.set_title("Hazard mode on 2014J")
    axd.set_ylim(-0.04, 0.085)
    axd.legend(loc="upper left", handlelength=1.0, borderaxespad=0.1, labelspacing=0.25)
    oa.panel_letter(axd, "d", dx=-0.30, dy=1.08)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.88, bottom=0.09)
    fig.savefig(OUT / "oulad_r3_fig_robustness.png"); fig.savefig(OUT / "oulad_r3_fig_robustness.pdf")
    log("figure written")



# ----------------------------------------------------------------------------
# 11. Methods note (every number is read from the result files)
# ----------------------------------------------------------------------------
def _md(df, floatfmt="{:.3f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) and not pd.isna(v)
                                     else ("" if pd.isna(v) else str(v)) for v in r) + " |")
    return "\n".join(out)


def _ci(r, m):
    return f"{r[m]:.3f} [{r[m + '_lo']:.3f}, {r[m + '_hi']:.3f}]"


def note():
    import platform, scipy, sklearn
    rd = lambda n: pd.read_csv(OUT / n)
    pop = pd.read_csv(OUT / "oulad_r3_population.csv", index_col=0)["value"]
    rep = rd("oulad_r3_reproduction.csv")
    cal = rd("oulad_r3_calendar.csv")
    h = rd("oulad_r3_holdout.csv")
    info = h[(h["analysis"] == "information") & (h["subgroup"] == "all") & (h["bootstrap"] == "student_clustered")]
    V = list(VARIANTS)
    # table 1: policies by information variant
    pols = ["tcdt", "landmark", "filtered", "logit", "forest", "stage1", "retro", "retro_path", "retro_na_path",
            "survtree", "majority"]
    t1 = []
    for m in pols:
        r = {"policy": m}
        for v in V:
            x = info[(info["variant"] == v) & (info["model"] == m)].iloc[0]
            r[f"{v} acc"] = x["accuracy"]; r[f"{v} timely"] = x["timely_sensitivity"]
        t1.append(r)
    t1 = pd.DataFrame(t1)
    t2 = []
    for o in ("landmark", "filtered", "logit", "forest", "survtree", "retro_path"):
        for v in V:
            x = info[(info["variant"] == v) & (info["model"] == f"tcdt_minus_{o}")].iloc[0]
            t2.append({"comparator": o, "variant": v, "accuracy": _ci(x, "accuracy"),
                       "timely sensitivity": _ci(x, "timely_sensitivity"), "precision": _ci(x, "precision"),
                       "alarm rate": _ci(x, "alarm_rate")})
    t2 = pd.DataFrame(t2)
    # bootstrap type
    full_c = info[(info["variant"] == "full") & (info["model"] == "tcdt_minus_filtered")].iloc[0]
    full_r = h[(h["variant"] == "full") & (h["bootstrap"] == "registration") & (h["model"] == "tcdt_minus_filtered")].iloc[0]
    # subgroups
    sg = []
    for v in ("full", "scorefree"):
        for g in ("new_students", "returning_students"):
            d = h[(h["variant"] == v) & (h["subgroup"] == g)]
            for m in ("tcdt", "tcdt_minus_landmark", "tcdt_minus_filtered", "tcdt_minus_logit", "tcdt_minus_forest"):
                x = d[d["model"] == m].iloc[0]
                sg.append({"variant": v, "subgroup": g, "n": int(x["n"]), "row": m, "accuracy": _ci(x, "accuracy"),
                           "timely sensitivity": _ci(x, "timely_sensitivity")})
    sg = pd.DataFrame(sg)
    # grouped CV
    g = rd("oulad_r3_gcv_summary.csv")
    gt = []
    for v in ("full", "scorefree"):
        for m in ("tcdt", "landmark", "filtered", "logit", "forest", "survtree", "retro_path", "tcdt_minus_landmark",
                  "tcdt_minus_filtered", "tcdt_minus_logit", "tcdt_minus_forest", "tcdt_minus_survtree"):
            x = g[(g["variant"] == v) & (g["model"] == m)].iloc[0]
            gt.append({"variant": v, "row": m,
                       "accuracy": f"{x['accuracy']:.3f} ({x['accuracy_p2.5']:.3f} to {x['accuracy_p97.5']:.3f})",
                       "timely sensitivity": f"{x['timely_sensitivity']:.3f} ({x['timely_sensitivity_p2.5']:.3f} to "
                                             f"{x['timely_sensitivity_p97.5']:.3f})",
                       "stratified CV (paper) accuracy": x["accuracy_stratified_cv_paper"]})
    gt = pd.DataFrame(gt)
    # endpoints
    ep = []
    e05 = h[(h["analysis"] == "endpoint") & (h["subgroup"] == "all")]
    epv = rd("oulad_r3_endpoints_prevtau.csv")
    for src_, lab in ((e05, "0.5"), (epv, "prevalence")):
        for t in ("withdrawn", "fail"):
            for v in ("full", "scorefree"):
                d = src_[(src_["target"] == t) & (src_["variant"] == v)]
                for m in ("tcdt", "landmark", "filtered", "logit", "forest", "survtree"):
                    x = d[d["model"] == m].iloc[0]
                    ep.append({"tau": lab if lab == "0.5" else f"{d['tau'].iloc[0]:.4f}", "target": t, "variant": v,
                               "policy": m, "balanced acc.": _ci(x, "balanced_accuracy"),
                               "timely sens.": _ci(x, "timely_sensitivity"), "alarm rate": x["alarm_rate"]})
    ep = pd.DataFrame(ep)
    # entry population
    en = h[h["subgroup"].str.startswith("entry")]
    et = []
    for t in ("withdrawn_or_fail", "withdrawn"):
        for v in ("full", "scorefree"):
            d = en[(en["target"] == t) & (en["variant"] == v)]
            for m in ("tcdt", "landmark", "filtered", "logit", "forest", "survtree"):
                x = d[d["model"] == m].iloc[0]
                et.append({"target": t, "variant": v, "policy": m, "n": int(x["n"]),
                           "timely sens.": _ci(x, "timely_sensitivity"), "actionable 14 d": _ci(x, "actionable_14")})
    et = pd.DataFrame(et)
    # label-available split
    la = h[h["analysis"] == "label_available_split"]
    lt_ = []
    for v in ("full", "scorefree"):
        for m in ("tcdt", "landmark", "filtered", "logit", "forest", "survtree", "tcdt_minus_landmark",
                  "tcdt_minus_filtered", "tcdt_minus_logit", "tcdt_minus_forest"):
            x = la[(la["variant"] == v) & (la["model"] == m)].iloc[0]
            lt_.append({"variant": v, "row": m, "accuracy": _ci(x, "accuracy"),
                        "timely sens.": _ci(x, "timely_sensitivity")})
    lt_ = pd.DataFrame(lt_)
    # lead time
    lead = rd("oulad_r3_leadtime.csv")
    ld = lead[(lead["analysis"] == "information") & lead["variant"].isin(["full", "scorefree"])][
        ["variant", "model", "actionable_0", "actionable_14", "actionable_30", "median_lead", "mean_lead_time"]]
    ld_ci = info[info["variant"].isin(["full", "scorefree"]) & info["model"].str.startswith("tcdt_minus")]
    ldc = pd.DataFrame([{"variant": r["variant"], "row": r["model"], "actionable 0 d": _ci(r, "actionable_0"),
                         "actionable 14 d": _ci(r, "actionable_14"), "actionable 30 d": _ci(r, "actionable_30")}
                        for _, r in ld_ci.iterrows() if r["model"].split("tcdt_minus_")[1] in
                        ("landmark", "filtered", "logit", "forest", "survtree", "retro_path")])
    # capacity
    cp = rd("oulad_r3_capacity.csv")
    ct = pd.DataFrame([{"capacity": r["capacity"], "row": r["model"],
                        "tau": "" if pd.isna(r["tau"]) else f"{r['tau']:.2f}",
                        "training CV alarm rate": r["cv_alarm_rate_train"],
                        "hold-out alarm rate": _ci(r, "alarm_rate"), "precision": _ci(r, "precision"),
                        "actionable 14 d": _ci(r, "actionable_14")} for _, r in cp.iterrows()])
    oi = rd("oulad_r3_operating_interpolated.csv")
    oit = oi[["model", "distinct_operating_points", "actionable_14_at_0.1", "actionable_14_at_0.2",
              "actionable_14_at_0.3", "actionable_14_at_0.4", "precision_at_0.2", "precision_at_0.3"]]
    grid = rd("oulad_r3_capacity_tau_grid.csv")
    # hazard
    hb = rd("oulad_r3_hazard_brier.csv"); hp = rd("oulad_r3_hazard_brier_pooled.csv")
    hbt = hb.pivot(index="interval", columns="model", values="brier").reset_index()
    hpt = hp.assign(interval=[f"[{a:.5f}, {b:.5f}]" for a, b in zip(hp["lo"], hp["hi"])])[
        ["model", "brier_pooled", "interval", "skill_vs_km"]]
    # structure
    st = rd("oulad_r3_structure.csv")
    stt = st[(st["analysis"] == "information") & st["model"].isin(["tcdt", "landmark", "filtered", "stage1",
                                                                     "retro", "retro_na_path", "survtree"])][
        ["variant", "model", "splits", "rules", "expanded_splits", "max_path", "mean_path", "questions", "tci",
         "uncovered", "unavailable"]]
    tp = rd("oulad_r3_tpt_holdout.csv"); tps = rd("oulad_r3_tpt_structure.csv")
    tpt_t = pd.DataFrame([{"variant": r["variant"], "row": r["model"], "accuracy": _ci(r, "accuracy"),
                           "timely sens.": _ci(r, "timely_sensitivity"), "alarm rate": _ci(r, "alarm_rate")}
                          for _, r in tp.iterrows()])
    # runtimes
    rts = {"hold-out policy runs (parallel)": rd("oulad_r3_runtimes_holdout.csv")["seconds"].sum(),
           "grouped CV (10 jobs)": rd("oulad_r3_runtimes_gcv.csv")["seconds"].sum(),
           "capacity tau search": rd("oulad_r3_runtimes_capacity.csv")["seconds_tau_search"].sum(),
           "TpT (5 variants, CV grid + fit)": rd("oulad_r3_runtimes_tpt.csv")["seconds_tpt_cv_and_fit"].sum()}
    rt_txt = "; ".join(f"{k} {v:.0f} s (CPU-seconds summed over workers)" for k, v in rts.items())
    tree_full = (OUT / "oulad_r3_tree_full.txt").read_text().splitlines()[0]
    tree_sf = (OUT / "oulad_r3_tree_scorefree.txt").read_text().splitlines()[0]
    sft = st[(st["analysis"] == "information") & (st["variant"] == "full")].set_index("model")
    d_lo, d_hi = cal.loc[cal["code_presentation"] == "2014B", "days_from_label_end_to_first_2014J_decision"].agg(["min", "max"])

    text = f"""# OULAD, round 3: methods note and results

All numbers below are read by `oulad_r3.py note` from the CSV files in `results_r3/`; nothing is typed by hand.

## Design (fixed before any test result of this round was looked at)

- **Data, objects, times, parameters.** As in `oulad_analysis.py`: UCI dataset 349, archive SHA-256 `{load_cache()['sha'] if (CACHE / 'oulad_r3_cache.pkl').exists() else ''}` (checked); registration = object; registrations unregistered on or before day 0 excluded; decision days {', '.join(map(str, TIMES))}; event = Withdrawn or Fail; train 2013B, 2013J, 2014B; hold-out 2014J; `tcdt.Params({', '.join(f'{k}={v}' for k, v in PAR.items())})` (node and child sizes 200 and 100); retrospective tables built from the raw logs as in the paper (the module's builder is replaced at call time; for `retro_na_path` the entries after departure are set missing).
- **Policies.** {', '.join(ALL_MODELS)} (colabsim, pinned environment); `tpt`, `tpt_path` (sklong). Comparators of the paired differences: {', '.join(COMPARATORS)}.
- **Intervals.** 95% percentile intervals from {N_BOOT} student-clustered bootstrap resamples of the hold-out (all registrations of a drawn `id_student`; seed {BOOT_SEED}; the same resamples for all policies; paired differences TCDT minus comparator). For the full-feature run the registration bootstrap is also reported.
- **Information variants.** `full`; `delay7`, `delay14`, `delay21` (a score counts at day d only if `date_submitted + delta <= d`; OULAD has no marking date, so the submission date is the only anchor); `scorefree` (the only score feature, `mean_score`, removed; submission counts, share and late submissions are submission events, known when they happen, and are kept). Primary robustness analysis: `scorefree`. A score not yet known is coded 0, as in the paper.
- **New vs returning students.** Returning = the student of the 2014J registration holds a training object (a registration at risk at day 30 in 2013B-2014B). Same fitted policies; bootstrap restricted to the subgroup.
- **Student-grouped CV.** Training presentations only; students shuffled with `numpy.random.default_rng({GCV_SEED} + r)` and split into {GCV_FOLDS} near-equal folds of students (`np.array_split`), r = 0..{GCV_REPEATS - 1}; predictions pooled within a repeat. Variability over repeats is the 2.5 and 97.5 percentiles of the {GCV_REPEATS} repeat values (with 5 values these are close to the minimum and maximum); this is variability, not an equivalence test.
- **Endpoints.** Withdrawn-only: event Withdrawn, non-event all students who completed the module (Pass, Distinction, Fail), because the operational question is retention, and a failing student is still registered and reachable at every decision time. Fail-only: event Fail, non-event Pass or Distinction, Withdrawn registrations removed from training and test, because a withdrawn student has no completion outcome and counting the withdrawal as 'not failed' would reward a policy for not flagging disengaged students. Entry population: the {int(pop['test_withdrawn_day1_to_30'])} hold-out registrations withdrawn in days 1-30 are added as events that no policy flags (Withdrawn-or-Fail and Withdrawn-only targets).
- **Calendar.** Starts assumed 1 February (B) and 1 October (J); presentation length from `courses.csv`; labels of a presentation are taken to be complete at its end (Withdrawn labels may be known earlier, Fail labels later, after the final assessment is marked; the marking lag is not in the data).
- **Lead time.** Alarm time = the decision day of the alarm. Event time: unregistration day for a dated withdrawal; module end (`module_presentation_length`) for Fail and for the {int(pop['test_withdrawn_without_date'])} hold-out withdrawals without a date (assumed to have left after the last decision). Actionable sensitivity at delay d: share of all events flagged with lead >= d days (d = 0: lead > 0); d = {', '.join(map(str, DELTAS))}.
- **Capacity matching.** `tcdt.choose_tau_for_capacity` on the training presentations only, {CAP_FOLDS} inner folds (seed {CAP_SEED}), models {', '.join(CAP_MODELS)}, tau grid {CAP_TAUS[0]:.2f}..{CAP_TAUS[-1]:.2f} step 0.05; the function is run once per model and its returned table is used for all three capacities ({', '.join(f'{c:.0%}' for c in CAPACITIES)}) with the function's own argmin rule.
- **Hazard mode.** Withdrawal hazard per interval (30,60], (60,120], (120,180], (180, end]; Fail and Pass survive all intervals; within-interval event time = unregistration day minus t_k; no censoring inside the intervals; the last interval length is the longest module (or latest withdrawal) minus 180. `tcdt.hazard_predictions` trained on 2013B-2014B with the `time` argument; interval Brier score (`tcdt.interval_brier`; with no censoring the IPCW weights are 1, checked against the plain Brier score) on 2014J; pooled over all person-intervals with the student-clustered bootstrap.
- **TpT.** `tcdt.run_tpt` on the raw-log retrospective table, gamma in {TPT_GAMMAS}, ccp_alpha in {TPT_ALPHAS}, 5-fold CV accuracy on training data only (full grid, not reduced), for every information variant.

## Added after looking at results (declared)

1. **Endpoint threshold.** With tau = 0.5 the Withdrawn-only endpoint (training event rate {epv[(epv['target'] == 'withdrawn')]['tau'].iloc[0]:.4f}) is degenerate: almost no policy raises an alarm. A second run uses tau = training event rate at day 30 for every policy (Withdrawn {epv[(epv['target'] == 'withdrawn')]['tau'].iloc[0]:.4f}, Fail {epv[(epv['target'] == 'fail')]['tau'].iloc[0]:.4f}); the rule uses training data only, but it was added after seeing the tau = 0.5 hold-out result.
2. **Tau grid extension.** At the largest tau of the base grid (0.95) the training-CV alarm rate of {int((grid[(grid['grid'] == 'base') & np.isclose(grid['tau'], 0.95)]['cv_alarm_rate'] > 0.10).sum())} of the {len(CAP_MODELS)} policies was still above 10% (diagnosed from the training-only CV table). The grid was extended by {', '.join(f'{t:.2f}' for t in CAP_TAUS_EXTRA)} with the same folds and seed and the tables merged. The base-grid hold-out evaluation is kept as `oulad_r3_capacity_basegrid_only.csv`.
3. **Operating curves.** Because the training-CV alarm rate of the tree policies transfers poorly to 2014J (discrete leaf risks; e.g. landmark and filtered cascades at tau 0.98 flag nobody in 2014J), hold-out operating curves over the whole tau grid are reported for display; nothing is selected on them.

## Results

**Reproduction.** {len(rep)} values of the previous `oulad_holdout_metrics.csv` ({rep['model'].nunique()} policies; metrics, structure counts and event/false-alarm counts by decision time, where defined) are reproduced; the largest absolute difference is {rep['abs_diff'].max():.3g}. Hold-out: {int(pop['test_registrations_at_risk_day30'])} registrations at risk at day 30 ({int(pop['test_events_withdrawn_or_fail'])} events), {int(pop['test_students'])} students, {int(pop['test_students_with_several_test_registrations'])} of them with more than one hold-out registration; {int(pop['test_registrations_of_returning_students'])} hold-out registrations belong to returning students and {int(pop['test_registrations_of_new_students'])} to new students. Training: {int(pop['train_registrations_at_risk_day30'])} registrations, {int(pop['train_students'])} students.

**Calendar.** Under the assumed start dates, the 2014B modules end {d_lo}-{d_hi} days before the first 2014J decision (day 30 = 2014-10-31); 2013B ends {cal.loc[cal['code_presentation'] == '2013B', 'days_from_label_end_to_first_2014J_decision'].min()} days and 2013J {cal.loc[cal['code_presentation'] == '2013J', 'days_from_label_end_to_first_2014J_decision'].min()}-{cal.loc[cal['code_presentation'] == '2013J', 'days_from_label_end_to_first_2014J_decision'].max()} days before it. The 2014B Withdrawn labels are therefore available by the first 2014J decision; the 2014B Fail labels are available only if the final assessment is marked within about a month. A split that uses only 2013B and 2013J for training (labels certainly complete) is reported below.

**Information availability (hold-out, student-clustered intervals).** Accuracy and timely sensitivity by variant:

{_md(t1)}

Paired differences TCDT minus comparator:

{_md(t2)}

Bootstrap type: for TCDT minus filtered (full features) the accuracy interval is [{full_c['accuracy_lo']:.3f}, {full_c['accuracy_hi']:.3f}] with the student-clustered and [{full_r['accuracy_lo']:.3f}, {full_r['accuracy_hi']:.3f}] with the registration bootstrap.

Fitted TCDTs: {tree_full[2:]}; {tree_sf[2:]}.

**New vs returning students (hold-out).**

{_md(sg)}

**Student-grouped CV on the training presentations** (mean over {GCV_REPEATS} repeats; in brackets the 2.5-97.5 percentiles over repeats):

{_md(gt)}

**Endpoints (hold-out).**

{_md(ep)}

**Entry population** (registrations withdrawn in days 1-30 counted as missed):

{_md(et)}

**Label-available split** (train 2013B + 2013J, test 2014J):

{_md(lt_)}

**Lead time (tau = 0.5, hold-out).**

{_md(ld)}

Paired differences of actionable sensitivity (TCDT minus comparator):

{_md(ldc)}

**Capacity-matched thresholds** (tau chosen on training data; realised hold-out rates differ from the targets):

{_md(ct)}

Training-CV alarm rates on the tau grid are in `oulad_r3_capacity_tau_grid.csv` ({len(grid)} rows). Hold-out operating curves interpolated at fixed alarm rates (display only):

{_md(oit)}

**Hazard mode out of sample** (interval Brier score on 2014J):

{_md(hbt, '{:.5f}')}

Pooled over person-intervals, with student-clustered 95% intervals; rows `tcdt_hazard_minus_*` are paired differences:

{_md(hpt, '{:.5f}')}

**Structure.** `rules` = root-to-leaf paths, `expanded_splits` = size of the single tree obtained by expanding a cascade below every non-alarm cell, `questions` = mean tests answered by a hold-out registration, `uncovered` = share of hold-out registrations whose path ends in a defer cell (with `open_defer_cells` = {int(sft.loc['tcdt', 'open_defer_cells'])} these are registrations that withdrew before the next decision time), `unavailable` = share whose retrospective path needs a variable observed after departure.

{_md(stt)}

**Time-penalised tree.**

{_md(tpt_t)}

{_md(tps)}

## Runtime and software

{rt_txt}. Machine: {os.cpu_count()} cores. colabsim: Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, scipy {scipy.__version__}, scikit-learn {sklearn.__version__}. sklong: Python 3.10, scikit-longitudinal 0.1.10 with scikit-lexicographical-trees 0.0.5 (scikit-learn 1.5.2 had been pulled in as a dependency and overwrote the fork's `sklearn` package; it was removed and the fork reinstalled before TpT was run). Seeds fixed: bootstrap {BOOT_SEED}, grouped CV {GCV_SEED}+r, capacity CV {CAP_SEED}, forest 0, TpT CV 0.
"""
    (OUT / "oulad_r3_methods.md").write_text(text)
    log(f"methods note: {len(text.split())} words")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    globals()[cmd]()
    log(f"{cmd} finished in {time.perf_counter() - t0:.0f} s")
