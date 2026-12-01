#!/usr/bin/env python3
"""pbc_r3.py -- round-3 (KAIS revision) analyses of the TCDT on the Mayo Clinic
PBC sequential data (pbcseq).  Reuses the data, stage-table and Kaplan-Meier
functions of pbc_analysis.py and the policies of tcdt.py (neither is edited).

    python pbc_r3.py hazard      # 1. censoring-aware hazard mode on all 312 patients
    python pbc_r3.py hazard_cv   # 2. 50 x 5-fold CV of one-interval hazards (death; death-or-transplant)
    python pbc_r3.py warning_cv  # 3. warning mode, old + new policies, lead time, IPCW (H = 5 and 4 years)
    python pbc_r3.py export_tpt  # 3b. stage tables and fold ids for the TpT run
    python pbc_r3.py tpt         # 3c. TpT policies (run in the 'sklong' environment)
    python pbc_r3.py capacity    # 3d. capacity-matched comparison (10 repeats, 3 inner folds)
    python pbc_r3.py summary     # tables of paired differences, figures, methods note

Design (fixed before any test result was seen; see results_r3/pbc_r3_methods.md)
  decision times  t = 0, 365, 730, 1095 days; hazard intervals (t_k, t_k+1], t_5 = 1460
  risk set at t_k futime > t_k (everybody, also in hazard mode)
  hazard target   death in the interval; time = min(futime, t_k+1) - t_k; transplantation
                  censors at its time (cause-specific hazard of death); sensitivity:
                  death or transplantation as a composite event
  warning target  death within 1826 days (primary) and 1461 days (sensitivity)
  CV              50 x 5-fold stratified (random_state = 1 + repeat), median imputation
                  fitted on the training fold, test predictions pooled within a repeat
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tcdt  # noqa: E402

OUT = os.environ.get("PBC_OUT", os.path.join(HERE, "results_r3", "pbc"))
PBC_OLD = os.environ.get("PBC_OLD", os.path.join(os.environ.get("TCDT_REF", os.path.join(HERE, "reference")), "r2", "pbc_cv_repeats.csv"))
N_JOBS = int(os.environ.get("PBC_JOBS", "8"))
T = [0, 365, 730, 1095]
K = 4
T_END = T + [1460]
DELTA = [365.0] * K                        # interval lengths
PAR = dict(alpha=0.05, minsplit=20, minbucket=7, maxdepth=2, tau=0.5)
REPEATS, FOLDS, SEED = int(os.environ.get("PBC_REPEATS", "50")), 5, 1
H_DAYS = {5: 1826, 4: 1461}
OLD_MODELS = ("tcdt", "landmark", "filtered", "retro", "stage1", "logit", "forest", "majority")
NEW_MODELS = ("retro_path", "retro_na_path", "survtree")
WARN_MODELS = OLD_MODELS + NEW_MODELS
HAZ_MODELS = ("tcdt_hazard", "km", "pp_tree", "logit_hazard")
LEAD_DELTAS = (0, 90, 180, 365)
CAP_REPEATS, CAP_INNER, CAP_SEED = int(os.environ.get("PBC_CAP_REPEATS", "10")), 3, 100
CAPACITIES = (0.10, 0.20, 0.30)
CAP_TAUS = tuple(float(v) for v in np.round(np.arange(0.05, 0.951, 0.05), 2))
CAP_MODELS = ("tcdt", "landmark", "filtered", "retro", "retro_path", "survtree", "logit", "forest")


def out(name):
    return os.path.join(OUT, name)


def _pbc():
    import pbc_analysis as P
    return P


# ----------------------------------------------------------------------------
# Data for the censoring-aware hazard mode
# ----------------------------------------------------------------------------
def hazard_sets(df, composite: bool = False):
    """Stage tables of everybody at risk at t_k (futime > t_k), the event
    indicator of the interval (t_k, t_k+1] and the time from t_k to the event,
    to censoring, or the interval length.  Transplantation censors at its time
    (composite=False) or is an event (composite=True)."""
    P = _pbc()
    b = P.baseline(df)
    Xall = P.stage_tables(df)
    codes = [1, 2] if composite else [2]
    Y, TT, rows = [], [], []
    for k in range(K):
        lo, hi = T_END[k], T_END[k + 1]
        ids = Xall[k].index
        assert (b.loc[ids, "futime"] > lo).all() and len(ids) == int((b["futime"] > lo).sum())
        fu, st = b.loc[ids, "futime"], b.loc[ids, "status"]
        inside = fu <= hi
        ev = (inside & st.isin(codes)).astype(int)
        tt = (np.minimum(fu, hi) - lo).astype(float)
        Y.append(ev); TT.append(tt)
        rows.append({"endpoint": "death_or_transplant" if composite else "death", "decision_time": k + 1,
                     "t_days": lo, "interval_end": hi, "at_risk": len(ids), "events": int(ev.sum()),
                     "deaths": int((inside & (st == 2)).sum()), "transplants": int((inside & (st == 1)).sum()),
                     "censored_alive": int((inside & (st == 0)).sum()),
                     "censored_in_interval": int(((ev == 0) & (tt < DELTA[k])).sum())})
    return Xall, Y, TT, pd.DataFrame(rows)


def km_at(time, event, at):
    P = _pbc()
    return P.kaplan_meier(time, event, at)


def harrell_c(h, event, time, group=None):
    """Harrell-type concordance among the objects at risk at the start of one
    interval: a pair (i, j) is comparable if i has the event at time t_i and j
    is still under observation after t_i (t_j > t_i, or t_j = t_i without
    event); concordant if h_i > h_j; ties in h count 1/2.  With `group` (the
    test fold) only pairs inside the same group are compared: pooling the
    predictions of different training folds would otherwise make even the
    no-split model anti-concordant (a test fold with more events has a training
    part with fewer events and hence a lower hazard)."""
    h, e, t = np.asarray(h, float), np.asarray(event, bool), np.asarray(time, float)
    g = np.zeros(len(h)) if group is None else np.asarray(group)
    num = den = 0.0
    for i in np.flatnonzero(e):
        comp = ((t > t[i]) | ((t == t[i]) & ~e)) & (g == g[i])
        comp[i] = False
        hj = h[comp]
        den += comp.sum()
        num += (h[i] > hj).sum() + 0.5 * (h[i] == hj).sum()
    return num / den if den else float("nan")


def tree_group_survival(tree, Xh, ids_by_group):
    """Survival implied by a censoring-aware hazard tree for a group of patients:
    product over k of (1 - mean leaf hazard of the group's members at risk at t_k)."""
    Hz = tree.hazards(Xh)
    res = {}
    for g, ids in ids_by_group.items():
        s, vals = 1.0, []
        for k in range(K):
            at = Xh[k].index.intersection(ids)
            hk = float(Hz.loc[at, f"h{k + 1}"].mean()) if len(at) else 0.0
            s *= 1.0 - hk
            vals.append((len(at), hk, s))
        res[g] = vals
    return res


def hazard_paths_cens(tree, Xh, Y, TT):
    """Every leaf of the censoring-aware hazard tree: rule, number at risk,
    events, censored inside the interval, Kaplan-Meier hazard, naive d/n and
    the survival along its path."""
    P = _pbc()
    rows = []

    def rec(nd, conds, surv, path):
        if nd.kind == "split":
            rec(nd.left, conds + [(nd.stage, nd.feature, "<=", nd.threshold)], surv, path)
            rec(nd.right, conds + [(nd.stage, nd.feature, ">", nd.threshold)], surv, path)
            return
        s_end = surv * (1.0 - nd.risk)
        rule = " & ".join(f"[t{st}] {P.short_condition(f, op, thr)}" for st, f, op, thr in conds) or "(all)"
        rows.append({"decision_time": nd.stage, "t_days": T[nd.stage - 1], "interval_end": T_END[nd.stage],
                     "leaf": nd.id, "path": "-".join(map(str, path + [nd.id])), "rule": rule, "n_at_risk": nd.n,
                     "events": nd.n_pos, "censored_in_interval": nd.n_cens, "hazard_km": nd.risk,
                     "hazard_naive_d_over_n": nd.n_pos / nd.n if nd.n else np.nan,
                     "survival_at_start": surv, "survival_at_end": s_end, "n_at_risk_next": nd.n_next})
        if nd.cont is not None:
            rec(nd.cont, conds, s_end, path + [nd.id])
    rec(tree.root, [], 1.0, [])
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 1. Censoring-aware hazard mode on all patients
# ----------------------------------------------------------------------------
def run_hazard():
    P = _pbc()
    t0 = time.time()
    df = P.load_data(); b = P.baseline(df)
    from scipy.stats import ecdf, CensoredData
    checks, counts, all_paths, km_rows = [], [], [], []
    trees = {}
    for composite in (False, True):
        ep = "death_or_transplant" if composite else "death"
        Xall, Y, TT, cnt = hazard_sets(df, composite)
        counts.append(cnt)
        codes = [1, 2] if composite else [2]
        ev_all = b["status"].isin(codes)
        km_hand = P.kaplan_meier(b["futime"], ev_all, T_END[1:])
        km_scipy = ecdf(CensoredData.right_censored(b["futime"].to_numpy(float), ~ev_all.to_numpy())).sf.evaluate(T_END[1:])
        Xi = [x.fillna(x.median()) for x in Xall]
        # (a) no split: product of the Kaplan-Meier interval hazards
        t0_ = tcdt.TCDT(tcdt.Params(**{**PAR, "maxdepth": 0}), mode="hazard").fit(Xi, Y, time=TT, interval_length=DELTA)
        p0 = hazard_paths_cens(t0_, Xi, Y, TT)
        assert len(p0) == K
        # (b) previous procedure: censored/transplanted inside the interval removed from its denominator
        keep = [Xi[k].index[~((Y[k] == 0) & (TT[k] < DELTA[k])).to_numpy()] for k in range(K)]
        Xold = [Xi[k].loc[keep[k]] for k in range(K)]
        Yold = [Y[k].loc[keep[k]] for k in range(K)]
        told = tcdt.TCDT(tcdt.Params(**{**PAR, "maxdepth": 0}), mode="hazard").fit(Xold, Yold)
        pold = P.hazard_paths(told)
        for k in range(K):
            checks.append({"endpoint": ep, "decision_time": k + 1, "interval_end": T_END[k + 1],
                           "at_risk": len(Xi[k]), "events": int(Y[k].sum()),
                           "censored_in_interval": int(cnt["censored_in_interval"].iloc[k]),
                           "hazard_censoring_aware": p0["hazard_km"].iloc[k],
                           "survival_censoring_aware_tree": p0["survival_at_end"].iloc[k],
                           "survival_km_hand": km_hand[k], "survival_km_scipy": km_scipy[k],
                           "abs_diff_tree_vs_km": abs(p0["survival_at_end"].iloc[k] - km_hand[k]),
                           "risk_set_previous": len(keep[k]), "hazard_previous": pold["hazard"].iloc[k],
                           "survival_previous_procedure": pold["survival_at_end"].iloc[k],
                           "diff_previous_minus_km": pold["survival_at_end"].iloc[k] - km_hand[k]})
        # (c) the fitted tree (maxdepth 2 per stage), all patients, medians of all patients
        tr = tcdt.TCDT(tcdt.Params(**PAR), mode="hazard").fit(Xi, Y, time=TT, interval_length=DELTA)
        trees[ep] = (tr, Xi, Y, TT)
        paths = hazard_paths_cens(tr, Xi, Y, TT); paths.insert(0, "endpoint", ep)
        all_paths.append(paths)
        with open(out(f"pbc_r3_hazard_tree_{ep}.txt"), "w") as f:
            f.write(f"TCDT, censoring-aware hazard mode, pbcseq, endpoint: {ep} in (t_k, t_k+1]; all 312 patients\n"
                    f"{tcdt.Params(**PAR)}; split tests on log-rank scores in the node; leaf value = Kaplan-Meier "
                    f"hazard of the interval\n"
                    + ("transplantation censors at its time (cause-specific hazard of death)\n" if not composite
                       else "death or transplantation is the event\n")
                    + f"structure: {tr.summary()}\n\n" + P.rule_text(tr) + "\n")
        # stage-1 groups against Kaplan-Meier
        groups = {"all": ("all patients", Xi[0].index), **P.stage1_groups(tr, Xi[0])}
        gs = tree_group_survival(tr, Xi, {g: ids for g, (_, ids) in groups.items()})
        for g, (label, ids) in groups.items():
            km_g = P.kaplan_meier(b.loc[ids, "futime"], ev_all.loc[ids], T_END[1:])
            for k in range(K):
                n_at, hk, s = gs[g][k]
                km_rows.append({"endpoint": ep, "group": g, "group_rule": label, "n_group": len(ids),
                                "decision_time": k + 1, "interval_end": T_END[k + 1], "at_risk": n_at,
                                "mean_leaf_hazard": hk, "survival_tree": s, "survival_km": km_g[k],
                                "difference": s - km_g[k]})
    chk = pd.DataFrame(checks)
    chk.to_csv(out("pbc_r3_hazard_km_check.csv"), index=False)
    pd.concat(counts).to_csv(out("pbc_r3_hazard_risk_sets.csv"), index=False)
    pd.concat(all_paths).to_csv(out("pbc_r3_hazard_paths.csv"), index=False)
    kmg = pd.DataFrame(km_rows); kmg.to_csv(out("pbc_r3_hazard_groups_km.csv"), index=False)
    print(chk[["endpoint", "decision_time", "survival_censoring_aware_tree", "survival_km_hand", "survival_km_scipy",
               "survival_previous_procedure", "diff_previous_minus_km"]].to_string())
    print("max |tree - KM| =", chk["abs_diff_tree_vs_km"].max())
    print(kmg.to_string())
    figure_hazard(trees["death"], b, out("pbc_r3_fig_hazard"))
    print(f"[hazard] {time.time() - t0:.1f} s")


# ----------------------------------------------------------------------------
# 2. Out-of-sample assessment of the hazard mode
# ----------------------------------------------------------------------------
def _hazard_repeat(args):
    Xall, Y, TT, strata, r, ep = args
    warnings.filterwarnings("ignore")
    from sklearn.model_selection import StratifiedKFold
    P = _pbc()
    par = tcdt.Params(**PAR)
    ids = Xall[0].index
    skf = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED + r)
    pooled, uncovered = {}, {}
    fold_of = pd.Series(-1, index=ids)
    for f, (tr, te) in enumerate(skf.split(ids, strata.loc[ids])):
        fold_of.iloc[te] = f
        Xi = P.impute(Xall, ids[tr])
        Xtr, Xte = tcdt.subset(Xi, ids[tr]), tcdt.subset(Xi, ids[te])
        ytr = [Y[k].loc[Xtr[k].index] for k in range(K)]
        ttr = [TT[k].loc[Xtr[k].index] for k in range(K)]
        pr = tcdt.hazard_predictions(Xtr, ytr, Xte, par, time_tr=ttr, interval_length=DELTA, models=HAZ_MODELS)
        # previous procedure: censored inside the interval dropped from its risk set, no event times
        keep = [Xtr[k].index[~((ytr[k] == 0) & (ttr[k] < DELTA[k])).to_numpy()] for k in range(K)]
        pg = tcdt.hazard_predictions([Xtr[k].loc[keep[k]] for k in range(K)], [ytr[k].loc[keep[k]] for k in range(K)],
                                     Xte, par, models=("tcdt_hazard",))
        pr["tcdt_hazard_grid"] = pg["tcdt_hazard"]
        for m in HAZ_MODELS + ("tcdt_hazard_grid",):
            for k in range(K):
                h = pr[m][k].astype(float)
                miss = h.isna()
                # a test object can reach a stage-(k-1) leaf that has no stage-k subtree because no
                # training object of that leaf was still at risk; it gets the training no-split hazard
                if miss.any():
                    h = h.where(~miss, pr["km"][k])
                uncovered.setdefault((m, k), 0)
                uncovered[(m, k)] += int(miss.sum())
                pooled.setdefault((m, k), []).append(h)
    rows = []
    for (m, k), parts in pooled.items():
        h = pd.concat(parts)
        ids_k = Xall[k].index
        h = h.loc[ids_k].astype(float)
        e, t = Y[k].loc[ids_k].to_numpy(bool), TT[k].loc[ids_k].to_numpy(float)
        rows.append({"endpoint": ep, "repeat": r, "model": m, "decision_time": k + 1, "n_at_risk": len(ids_k),
                     "events": int(e.sum()), "censored_in_interval": int(((~e) & (t < DELTA[k])).sum()),
                     "brier": tcdt.interval_brier(1.0 - h.to_numpy(), e, t, DELTA[k]),
                     "mean_predicted_hazard": float(h.mean()), "observed_km_hazard": tcdt.km_interval_hazard(t, e),
                     "concordance": harrell_c(h.to_numpy(), e, t, fold_of.loc[ids_k].to_numpy()),
                     "concordance_pooled_folds": harrell_c(h.to_numpy(), e, t),
                     "n_distinct_predictions": int(h.nunique()), "uncovered_filled_with_km": uncovered[(m, k)]})
    return rows


def run_hazard_cv():
    P = _pbc()
    t0 = time.time()
    df = P.load_data(); b = P.baseline(df)
    reps = []
    with ProcessPoolExecutor(max_workers=N_JOBS) as pool:
        for composite in (False, True):
            ep = "death_or_transplant" if composite else "death"
            Xall, Y, TT, _ = hazard_sets(df, composite)
            codes = [1, 2] if composite else [2]
            strata = (b["status"].isin(codes) & (b["futime"] <= T_END[-1])).astype(int)
            t1 = time.time()
            jobs = [(Xall, Y, TT, strata, r, ep) for r in range(REPEATS)]
            for rows in pool.map(_hazard_repeat, jobs):
                reps.extend(rows)
            print(f"[hazard_cv] {ep}: {REPEATS} x {FOLDS} folds, {time.time() - t1:.0f} s")
    rep = pd.DataFrame(reps)
    rep.to_csv(out("pbc_r3_hazard_cv_repeats.csv"), index=False)
    print(f"[hazard_cv] {time.time() - t0:.0f} s")


def summarise_hazard_cv():
    rep = pd.read_csv(out("pbc_r3_hazard_cv_repeats.csv"))
    rep["calibration_diff"] = rep["mean_predicted_hazard"] - rep["observed_km_hazard"]
    # mean over the four intervals per repeat
    agg = rep.groupby(["endpoint", "repeat", "model"]).agg(brier=("brier", "mean"), concordance=("concordance", "mean"),
                                                          calibration_abs=("calibration_diff", lambda v: np.abs(v).mean())).reset_index()
    agg["decision_time"] = "mean"
    km = rep[rep.model == "km"].set_index(["endpoint", "repeat", "decision_time"])["brier"]
    rep["scaled_brier"] = 1.0 - rep["brier"] / km.loc[list(zip(rep.endpoint, rep.repeat, rep.decision_time))].to_numpy()
    kma = agg[agg.model == "km"].set_index(["endpoint", "repeat"])["brier"]
    agg["scaled_brier"] = 1.0 - agg["brier"] / kma.loc[list(zip(agg.endpoint, agg.repeat))].to_numpy()
    agg["calibration_diff"] = np.nan
    long = pd.concat([rep.assign(decision_time=rep["decision_time"].astype(str)), agg], ignore_index=True)
    long["calibration_abs"] = long["calibration_abs"].fillna(long["calibration_diff"].abs())
    rows = []
    for (ep, m, dt), g in long.groupby(["endpoint", "model", "decision_time"], sort=False):
        row = {"endpoint": ep, "model": m, "interval": dt, "n_repeats": len(g)}
        if dt != "mean":
            row.update({"n_at_risk": int(g["n_at_risk"].iloc[0]), "events": int(g["events"].iloc[0]),
                        "censored_in_interval": int(g["censored_in_interval"].iloc[0]),
                        "observed_km_hazard": float(g["observed_km_hazard"].iloc[0])})
        for c in ("brier", "scaled_brier", "concordance", "mean_predicted_hazard", "calibration_diff", "calibration_abs"):
            v = g[c].astype(float).dropna()
            if len(v):
                row[f"{c}_mean"] = v.mean(); row[f"{c}_p2.5"] = v.quantile(0.025); row[f"{c}_p97.5"] = v.quantile(0.975)
        rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(out("pbc_r3_hazard_cv_summary.csv"), index=False)
    prs = []
    for (ep, dt), g in long.groupby(["endpoint", "decision_time"], sort=False):
        w = g.set_index(["repeat", "model"])[["brier", "scaled_brier", "concordance", "calibration_abs"]].unstack("model")
        for c in ("brier", "scaled_brier", "concordance", "calibration_abs"):
            for other in [m for m in w[c].columns if m != "tcdt_hazard"]:
                d = (w[c]["tcdt_hazard"] - w[c][other]).dropna()
                if len(d) == 0:
                    continue
                prs.append({"endpoint": ep, "interval": dt, "metric": c, "comparison": f"tcdt_hazard - {other}",
                            "mean_difference": d.mean(), "p2.5": d.quantile(0.025), "p97.5": d.quantile(0.975),
                            "share_of_repeats_positive": float((d > 0).mean()), "n_repeats": len(d)})
    pd.DataFrame(prs).to_csv(out("pbc_r3_hazard_cv_paired.csv"), index=False)
    return summ, pd.DataFrame(prs)


# ----------------------------------------------------------------------------
# 3. Warning mode: old and new policies, lead time, IPCW
# ----------------------------------------------------------------------------
def _warn_repeat(args):
    X, y, r, models = args
    warnings.filterwarnings("ignore")
    from sklearn.model_selection import StratifiedKFold
    P = _pbc()
    par = tcdt.Params(**PAR)
    ids = X[0].index
    last = tcdt.last_stage_of(X)
    skf = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED + r)
    pooled, extra, secs = {}, {}, {}
    for tr, te in skf.split(ids, y.loc[ids]):
        Xi = P.impute(X, ids[tr])
        for m in models:                              # one call per policy, to time each policy
            t0 = time.time()
            res, preds = tcdt.run_policies(Xi, y, ids[tr], ids[te], par, models=(m,), seed=SEED + r,
                                           return_predictions=True)
            secs[m] = secs.get(m, 0.0) + time.time() - t0
            for name, p in preds.items():
                pooled.setdefault(name, []).append(p)
            for _, row in res.iterrows():
                extra.setdefault(row["model"], []).append({k: row.get(k) for k in tcdt.EXTRA_COLUMNS})
    rows, pr = [], []
    for name, parts in pooled.items():
        p = pd.concat(parts)
        row = P._pooled_row(r, name, p, y, last, extra[name])
        row["seconds"] = secs.get(name, np.nan)
        rows.append(row)
        pr.append(pd.DataFrame({"repeat": r, "model": name, "id": p.index, "pred": p["pred"].to_numpy(int),
                                "stage": p["stage"].to_numpy(int)}))
    return rows, pd.concat(pr)


def censoring_weights(b, H, transplant_is_event=False):
    """IPCW weights for the horizon target: 1/G(T_i-) for events by H, 1/G(H)
    for patients followed beyond H, 0 for the unresolved ones; G is the
    Kaplan-Meier estimate of the censoring distribution (censoring = alive at
    the end of follow-up, or transplantation when it is not an event)."""
    codes = [1, 2] if transplant_is_event else [2]
    t = b["futime"].to_numpy(float)
    ev = b["status"].isin(codes).to_numpy()
    cens = ~ev
    u = np.unique(t[cens])
    G, g = [], 1.0
    for v in u:                                     # events at v are still at risk of censoring at v
        g *= 1.0 - ((t == v) & cens).sum() / (t >= v).sum()
        G.append(g)
    G = np.asarray(G)
    def G_before(x):
        j = np.searchsorted(u, x, side="left") - 1
        return np.where(j >= 0, G[np.clip(j, 0, None)], 1.0)
    def G_at(x):
        j = np.searchsorted(u, x, side="right") - 1
        return np.where(j >= 0, G[np.clip(j, 0, None)], 1.0)
    w = np.zeros(len(t))
    e_h = ev & (t <= H)
    s_h = t > H
    w[e_h] = 1.0 / G_before(t[e_h])
    w[s_h] = 1.0 / G_at(np.full(s_h.sum(), float(H)))
    return pd.Series(w, index=b.index)


def ipcw_metrics(y, pred, stage, last, w):
    y, pred, w = np.asarray(y, int), np.asarray(pred, int), np.asarray(w, float)
    lead = np.asarray(last) - np.asarray(stage)
    div = lambda a, c: a / c if c else float("nan")
    tp = (w * (y == 1) * (pred == 1)).sum(); fn = (w * (y == 1) * (pred == 0)).sum()
    fp = (w * (y == 0) * (pred == 1)).sum(); tn = (w * (y == 0) * (pred == 0)).sum()
    sens, spec = div(tp, tp + fn), div(tn, tn + fp)
    return {"ipcw_accuracy": div(tp + tn, tp + tn + fp + fn), "ipcw_sensitivity": sens, "ipcw_specificity": spec,
            "ipcw_precision": div(tp, tp + fp), "ipcw_balanced_accuracy": (sens + spec) / 2,
            "ipcw_timely_sensitivity": div((w * (y == 1) * (pred == 1) * (lead >= 0)).sum(), tp + fn),
            "ipcw_alarm_rate": div(tp + fp, tp + tn + fp + fn), "ipcw_event_share": div(tp + fn, tp + tn + fp + fn)}


def run_warning_cv():
    P = _pbc()
    t0 = time.time()
    df = P.load_data(); b = P.baseline(df)
    for H in (5, 4):
        y, unres = P.warning_target(b, H_DAYS[H])
        X = tcdt.subset(P.stage_tables(df), y.index)
        t1 = time.time()
        rows, preds = [], []
        with ProcessPoolExecutor(max_workers=N_JOBS) as pool:
            for rr, pp in pool.map(_warn_repeat, [(X, y, r, WARN_MODELS) for r in range(REPEATS)]):
                rows.extend(rr); preds.append(pp)
        rep = pd.DataFrame(rows); pr = pd.concat(preds)
        # lead time and IPCW on the pooled predictions
        last = tcdt.last_stage_of(X)
        w = censoring_weights(b, H_DAYS[H])
        extra = []
        for (r, m), g in pr.groupby(["repeat", "model"], sort=False):
            g = g.set_index("id")
            yy = y.loc[g.index]
            lt = tcdt.lead_time_metrics(yy, g["pred"], g["stage"], b.loc[g.index, "futime"], T, LEAD_DELTAS)
            ip = ipcw_metrics(yy, g["pred"], g["stage"], last.loc[g.index], w.loc[g.index])
            extra.append({"repeat": r, "model": m, **lt, **ip})
        rep = rep.merge(pd.DataFrame(extra), on=["repeat", "model"])
        rep.insert(0, "horizon_days", H_DAYS[H])
        rep.to_csv(out(f"pbc_r3_warning_cv_repeats_H{H}.csv"), index=False)
        pr.to_csv(out(f"pbc_r3_warning_cv_predictions_H{H}.csv.gz"), index=False)
        print(f"[warning_cv] H={H_DAYS[H]}: n={len(y)}, events={int(y.sum())}, unresolved={len(unres)}, "
              f"{time.time() - t1:.0f} s")
    print(f"[warning_cv] {time.time() - t0:.0f} s")


def check_old_policies():
    """The old policies must reproduce pbc_cv_repeats.csv / pbc_cv_metrics.csv of the paper."""
    new = pd.read_csv(out("pbc_r3_warning_cv_repeats_H5.csv"))
    if not os.path.exists(PBC_OLD):
        print("[check] previous pbc_cv_repeats.csv not found, reproduction check skipped")
        return None
    old = pd.read_csv(PBC_OLD)
    old = old[old.model.isin(OLD_MODELS)]
    old = old[old.repeat.isin(new.repeat.unique())]       # a run with fewer repeats compares the repeats it has
    cols = [c for c in old.columns if c not in ("repeat", "model") and c in new.columns]
    a = old.set_index(["repeat", "model"])[cols].sort_index()
    c = new.set_index(["repeat", "model"]).loc[a.index, cols]
    diff = (a.astype(float) - c.astype(float)).abs()
    mx = float(np.nanmax(diff.to_numpy()))
    nan_mismatch = int((a.isna() != c.isna()).to_numpy().sum())
    oldm = pd.read_csv(os.path.join(os.path.dirname(PBC_OLD), "pbc_cv_metrics.csv"))
    oldm = oldm[oldm.model.isin(OLD_MODELS)]
    rows = []
    for _, rw in oldm.iterrows():
        if rw["metric"] in new.columns:
            v = new.loc[new.model == rw["model"], rw["metric"]].astype(float).mean()
            rows.append({"model": rw["model"], "metric": rw["metric"], "paper_mean": rw["mean"], "r3_mean": v,
                         "abs_diff": abs(v - rw["mean"]) if pd.notna(v) and pd.notna(rw["mean"]) else np.nan})
    chk = pd.DataFrame(rows)
    chk.to_csv(out("pbc_r3_check_old_policies.csv"), index=False)
    print(f"[check] old policies: {len(a)} repeat x model rows, {len(cols)} columns, max |diff| = {mx:.3g}, "
          f"NaN mismatches = {nan_mismatch}; max |diff| of means vs pbc_cv_metrics.csv = {chk['abs_diff'].max():.3g}")
    return mx, nan_mismatch, float(chk["abs_diff"].max())


# ----------------------------------------------------------------------------
# 3b/3c. TpT (scikit-longitudinal) in the 'sklong' environment
# ----------------------------------------------------------------------------
def export_tpt():
    """Write the raw stage tables, target and the fold ids (identical to the
    other runs) so that the 'sklong' environment does not need to re-download."""
    from sklearn.model_selection import StratifiedKFold
    P = _pbc()
    df = P.load_data(); b = P.baseline(df)
    os.makedirs(out("tpt_input"), exist_ok=True)
    y, _ = P.warning_target(b, H_DAYS[5])
    X = tcdt.subset(P.stage_tables(df), y.index)
    for k, x in enumerate(X, start=1):
        x.to_csv(out(f"tpt_input/X{k}.csv"), float_format="%.17g")
    y.rename("y").to_csv(out("tpt_input/y.csv"))
    ids = X[0].index
    rows = []
    for r in range(REPEATS):
        skf = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED + r)
        for f, (tr, te) in enumerate(skf.split(ids, y.loc[ids])):
            rows += [{"repeat": r, "fold": f, "id": int(i)} for i in ids[te]]
    pd.DataFrame(rows).to_csv(out("tpt_input/folds.csv"), index=False)
    b[["futime", "status"]].to_csv(out("tpt_input/baseline.csv"))
    print("[export_tpt] done")


def _tpt_repeat(args):
    r, = args
    warnings.filterwarnings("ignore")
    X = [pd.read_csv(out(f"tpt_input/X{k}.csv"), index_col=0) for k in range(1, K + 1)]
    y = pd.read_csv(out("tpt_input/y.csv"), index_col=0)["y"]
    folds = pd.read_csv(out("tpt_input/folds.csv"))
    folds = folds[folds.repeat == r]
    par = tcdt.Params(**PAR)
    ids = X[0].index
    pooled, info = {}, []
    t0 = time.time()
    for f in range(FOLDS):
        te = pd.Index(folds.loc[folds.fold == f, "id"].to_numpy())
        tr = ids.difference(te)
        Xi = [x.fillna(x.loc[x.index.intersection(tr)].median()) for x in X]
        res, preds, grid, root = tcdt.run_tpt(Xi, y, tr, te, par, seed=SEED + r, return_predictions=True)
        for name, p in preds.items():
            pooled.setdefault(name, []).append(p)
        info.append({"repeat": r, "fold": f, "gamma": float(res["gamma"].iloc[0]), "ccp_alpha": float(res["ccp_alpha"].iloc[0]),
                     "splits": float(res["splits"].iloc[0]), "tci": float(res["tci"].iloc[0]),
                     "unavailable": float(res.loc[res.model == "tpt_path", "unavailable"].iloc[0])})
    secs = time.time() - t0
    last = tcdt.last_stage_of(X)
    rows, pr = [], []
    inf = pd.DataFrame(info)
    for name, parts in pooled.items():
        p = pd.concat(parts)
        yy = y.loc[p.index]
        row = {"repeat": r, "model": name, **tcdt.classification_metrics(yy, p["pred"]),
               **tcdt.timeliness_metrics(yy, p["pred"], p["stage"], last.loc[p.index])}
        for k in range(1, K + 1):
            row[f"events_flagged_t{k}"] = int(((yy == 1) & (p["pred"] == 1) & (p["stage"] == k)).sum())
            row[f"false_alarms_t{k}"] = int(((yy == 0) & (p["pred"] == 1) & (p["stage"] == k)).sum())
        row.update({"splits": inf["splits"].mean(), "tci": inf["tci"].mean(), "seconds": secs})
        if name == "tpt_path":
            row["unavailable"] = inf["unavailable"].mean()
        rows.append(row)
        pr.append(pd.DataFrame({"repeat": r, "model": name, "id": p.index, "pred": p["pred"].to_numpy(int),
                                "stage": p["stage"].to_numpy(int)}))
    return rows, pd.concat(pr), info


def run_tpt():
    import sklearn
    t0 = time.time()
    reps = int(os.environ.get("PBC_TPT_REPEATS", str(REPEATS)))
    rows, preds, infos = [], [], []
    with ProcessPoolExecutor(max_workers=N_JOBS) as pool:
        for rr, pp, ii in pool.map(_tpt_repeat, [(r,) for r in range(reps)]):
            rows.extend(rr); preds.append(pp); infos.extend(ii)
    pd.DataFrame(rows).to_csv(out("pbc_r3_tpt_cv_repeats.csv"), index=False)
    pd.concat(preds).to_csv(out("pbc_r3_tpt_cv_predictions.csv.gz"), index=False)
    pd.DataFrame(infos).to_csv(out("pbc_r3_tpt_cv_folds.csv"), index=False)
    print(f"[tpt] {reps} repeats, sklearn {sklearn.__version__}, {time.time() - t0:.0f} s")


def tpt_postprocess():
    """Lead time and IPCW of the TpT predictions (computed in the main environment)."""
    P = _pbc()
    df = P.load_data(); b = P.baseline(df)
    y, _ = P.warning_target(b, H_DAYS[5])
    X = tcdt.subset(P.stage_tables(df), y.index)
    last = tcdt.last_stage_of(X)
    w = censoring_weights(b, H_DAYS[5])
    rep = pd.read_csv(out("pbc_r3_tpt_cv_repeats.csv"))
    pr = pd.read_csv(out("pbc_r3_tpt_cv_predictions.csv.gz"))
    extra = []
    for (r, m), g in pr.groupby(["repeat", "model"], sort=False):
        g = g.set_index("id"); yy = y.loc[g.index]
        extra.append({"repeat": r, "model": m,
                      **tcdt.lead_time_metrics(yy, g["pred"], g["stage"], b.loc[g.index, "futime"], T, LEAD_DELTAS),
                      **ipcw_metrics(yy, g["pred"], g["stage"], last.loc[g.index], w.loc[g.index])})
    rep = rep.drop(columns=[c for c in rep.columns if c.startswith(("actionable", "median_lead", "mean_lead_time", "ipcw"))])
    rep = rep.merge(pd.DataFrame(extra), on=["repeat", "model"])
    rep.insert(0, "horizon_days", H_DAYS[5])
    return rep


# ----------------------------------------------------------------------------
# 3d. Capacity-matched comparison
# ----------------------------------------------------------------------------
def _pick(tab, cap):
    j = int(np.argmin(np.abs(tab["cv_alarm_rate"].to_numpy() - cap) + 1e-9 * np.arange(len(tab))))
    return float(tab["tau"].iloc[j])


def _cap_repeat(args):
    X, y, futime, r = args
    warnings.filterwarnings("ignore")
    from sklearn.model_selection import StratifiedKFold
    P = _pbc()
    par = tcdt.Params(**PAR)
    ids = X[0].index
    last = tcdt.last_stage_of(X)
    skf = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED + r)
    pooled, taus, secs = {}, [], {}
    for f, (tr, te) in enumerate(skf.split(ids, y.loc[ids])):
        Xi = P.impute(X, ids[tr])
        chosen = {cap: {} for cap in CAPACITIES}
        for m in CAP_MODELS:
            t0 = time.time()
            _, tab = tcdt.choose_tau_for_capacity(Xi, y, ids[tr], m, CAPACITIES[0], CAP_TAUS, par, folds=CAP_INNER,
                                                  seed=CAP_SEED + r)
            secs[m] = secs.get(m, 0.0) + time.time() - t0
            for cap in CAPACITIES:
                tau = _pick(tab, cap)
                chosen[cap][m] = tau
                taus.append({"repeat": r, "fold": f, "model": m, "capacity": cap, "tau": tau,
                             "cv_alarm_rate": float(tab.loc[tab.tau == tau, "cv_alarm_rate"].iloc[0])})
        for cap in CAPACITIES:
            _, preds = tcdt.run_policies(Xi, y, ids[tr], ids[te], par, models=CAP_MODELS, seed=SEED + r,
                                         return_predictions=True, tau_by_model=chosen[cap])
            for name, p in preds.items():
                pooled.setdefault((cap, name), []).append(p)
    rows = []
    for (cap, name), parts in pooled.items():
        p = pd.concat(parts)
        yy = y.loc[p.index]
        row = {"repeat": r, "capacity": cap, "model": name, "alarm_rate": float(p["pred"].mean()),
               **tcdt.classification_metrics(yy, p["pred"]),
               **tcdt.timeliness_metrics(yy, p["pred"], p["stage"], last.loc[p.index]),
               **tcdt.lead_time_metrics(yy, p["pred"], p["stage"], futime.loc[p.index], T, LEAD_DELTAS),
               "tau_selection_seconds": secs.get(name, np.nan)}
        rows.append(row)
    return rows, taus


def run_capacity():
    P = _pbc()
    t0 = time.time()
    df = P.load_data(); b = P.baseline(df)
    y, _ = P.warning_target(b, H_DAYS[5])
    X = tcdt.subset(P.stage_tables(df), y.index)
    rows, taus = [], []
    with ProcessPoolExecutor(max_workers=N_JOBS) as pool:
        for rr, tt in pool.map(_cap_repeat, [(X, y, b["futime"], r) for r in range(CAP_REPEATS)]):
            rows.extend(rr); taus.extend(tt)
    pd.DataFrame(rows).to_csv(out("pbc_r3_capacity_repeats.csv"), index=False)
    pd.DataFrame(taus).to_csv(out("pbc_r3_capacity_taus.csv"), index=False)
    print(f"[capacity] {CAP_REPEATS} repeats x {FOLDS} folds, inner {CAP_INNER} folds, {time.time() - t0:.0f} s")


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
GROUP_COLOURS = ["#0072B2", "#E69F00", "#B2182B", "#009E73", "#7A5195", "#8C8C8C"]
HAZ_STYLE = {"tcdt_hazard": ("TCDT hazard", "#0072B2", "o"), "pp_tree": ("person-period tree", "#D55E00", "s"),
             "logit_hazard": ("logistic hazard", "#009E73", "D"), "km": ("Kaplan-Meier (no split)", "#8C8C8C", "^"),
             "tcdt_hazard_grid": ("TCDT hazard, previous procedure", "#56B4E9", "v")}


def set_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5, "axes.titlelocation": "left",
        "legend.fontsize": 7, "legend.frameon": False, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.linewidth": 0.6, "axes.spines.right": False, "axes.spines.top": False,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "lines.linewidth": 1.0, "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans",
        "savefig.bbox": "tight", "savefig.dpi": 300, "figure.dpi": 200})


def figure_hazard(fitted, b, stem):
    """(a) stage-1 groups of the censoring-aware hazard tree: Kaplan-Meier curves
    and the tree's group survival; (b) survival along every path."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    P = _pbc()
    tree, Xi, Y, TT = fitted
    set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.76, 2.55), sharey=True, gridspec_kw={"wspace": 0.10})
    groups = P.stage1_groups(tree, Xi[0])
    colour = {lid: GROUP_COLOURS[i % len(GROUP_COLOURS)] for i, lid in enumerate(groups)}
    gs = tree_group_survival(tree, Xi, {g: ids for g, (_, ids) in groups.items()})
    yrs = np.asarray(T_END) / 365.25
    for lid, (label, ids) in groups.items():
        t, s = P.km_curve(b.loc[ids, "futime"], b.loc[ids, "status"] == 2)
        keep = t <= T_END[-1]
        t, s = np.r_[t[keep], T_END[-1]], np.r_[s[keep], s[keep][-1]]
        ax1.step(t / 365.25, s, where="post", color=colour[lid], lw=0.9)
        ax1.plot(yrs, np.r_[1.0, [v[2] for v in gs[lid]]], ls="none", marker="o", ms=3.6, mfc="white",
                 mec=colour[lid], mew=0.9, zorder=5)
    ax1.legend([Line2D([], [], color="#555555", lw=0.9),
                Line2D([], [], ls="none", marker="o", ms=3.6, mfc="white", mec="#555555", mew=0.9)],
               ["Kaplan-Meier", "hazard tree"], loc="lower left", handletextpad=0.4, borderaxespad=0.2)
    ax1.set_xlabel("years since enrolment"); ax1.set_ylabel("probability of surviving")
    paths = hazard_paths_cens(tree, Xi, Y, TT)
    term = paths[paths["decision_time"] == K]
    ends = []
    for _, leaf in term.iterrows():
        ids_path = [int(i) for i in leaf["path"].split("-")]
        seg = paths.set_index("leaf").loc[ids_path]
        s = np.r_[1.0, seg["survival_at_end"].to_numpy()]
        col = colour[ids_path[0]]
        ax2.plot(yrs, s, color=col, lw=0.8, marker="o", ms=2.0)
        ends.append((s[-1], col, int(leaf["n_at_risk"])))
    ends.sort(key=lambda e: e[0])
    ypos, gap = [], 0.075
    for s_end, _, _ in ends:
        ypos.append(s_end if not ypos else max(s_end, ypos[-1] + gap))
    shift = max(0.0, ypos[-1] - 1.0)
    for (s_end, col, n), yp in zip(ends, ypos):
        ax2.annotate(f"{s_end:.2f} (n={n})", xy=(yrs[-1], s_end), xytext=(yrs[-1] + 0.25, yp - shift), color=col,
                     fontsize=6.5, va="center", ha="left",
                     arrowprops=dict(arrowstyle="-", lw=0.4, color=col, shrinkA=0, shrinkB=1))
    ax2.set_xlabel("years since enrolment")
    for ax in (ax1, ax2):
        ax.set_xticks(range(5)); ax.set_ylim(0.0, 1.03)
    ax1.set_xlim(-0.1, 4.15); ax2.set_xlim(-0.1, 5.45)
    ax1.text(-0.2, 1.02, "a", transform=ax1.transAxes, fontsize=8.5, fontweight="bold", va="bottom")
    ax2.text(-0.06, 1.02, "b", transform=ax2.transAxes, fontsize=8.5, fontweight="bold", va="bottom")
    fig.legend([Line2D([], [], color=colour[lid], lw=1.4) for lid in groups],
               [f"{label} (n={len(ids)})" for label, ids in groups.values()], loc="upper center",
               bbox_to_anchor=(0.5, 0.0), ncol=1, handletextpad=0.4,
               columnspacing=1.0, title="group formed at enrolment (first stage of the hazard tree)", title_fontsize=7)
    fig.savefig(stem + ".png"); fig.savefig(stem + ".pdf")
    plt.close(fig)


def figure_hazard_cv(summ, stem, endpoint="death"):
    """(a) IPCW interval Brier score per interval; (b) calibration in the large."""
    import matplotlib.pyplot as plt
    set_style()
    s = summ[summ.endpoint == endpoint]
    models = ["km", "tcdt_hazard", "pp_tree", "logit_hazard"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.76, 2.3), gridspec_kw={"wspace": 0.38})
    x = np.arange(K)
    off = np.linspace(-0.24, 0.24, len(models))
    for j, m in enumerate(models):
        g = s[(s.model == m) & (s.interval != "mean")].copy()
        g["k"] = g["interval"].astype(int) - 1
        g = g.sort_values("k")
        lab, col, mk = HAZ_STYLE[m]
        ax1.errorbar(g["k"] + off[j], g["brier_mean"], yerr=[g["brier_mean"] - g["brier_p2.5"], g["brier_p97.5"] - g["brier_mean"]],
                     ls="none", marker=mk, ms=3.2, color=col, lw=0.7, capsize=0, label=lab)
        ax2.errorbar(g["k"] + off[j], g["mean_predicted_hazard_mean"],
                     yerr=[g["mean_predicted_hazard_mean"] - g["mean_predicted_hazard_p2.5"],
                           g["mean_predicted_hazard_p97.5"] - g["mean_predicted_hazard_mean"]],
                     ls="none", marker=mk, ms=3.2, color=col, lw=0.7, capsize=0)
    obs = s[(s.model == "km") & (s.interval != "mean")].copy()
    obs["k"] = obs["interval"].astype(int) - 1
    obs = obs.sort_values("k")
    for k, v in zip(obs["k"], obs["observed_km_hazard"]):
        ax2.plot([k - 0.36, k + 0.36], [v, v], color="black", lw=0.9)
    ticks = [f"{T_END[k] // 365}-{T_END[k + 1] // 365}" for k in range(K)]
    for ax in (ax1, ax2):
        ax.set_xticks(x); ax.set_xticklabels(ticks); ax.set_xlabel("interval (years since enrolment)")
        ax.set_xlim(-0.5, K - 0.5)
    ax1.set_ylabel("IPCW Brier score of the interval")
    ax2.set_ylabel("one-year hazard of death")
    ax2.set_ylim(bottom=0)
    from matplotlib.lines import Line2D
    h, l = ax1.get_legend_handles_labels()
    h.append(Line2D([], [], color="black", lw=0.9)); l.append("Kaplan-Meier, observed")
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, handletextpad=0.3, columnspacing=1.0)
    ax1.text(-0.3, 1.02, "a", transform=ax1.transAxes, fontsize=8.5, fontweight="bold", va="bottom")
    ax2.text(-0.3, 1.02, "b", transform=ax2.transAxes, fontsize=8.5, fontweight="bold", va="bottom")
    fig.savefig(stem + ".png"); fig.savefig(stem + ".pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Summary tables
# ----------------------------------------------------------------------------
def summarise_warning():
    reps = []
    for H in (5, 4):
        reps.append(pd.read_csv(out(f"pbc_r3_warning_cv_repeats_H{H}.csv")))
    if os.path.exists(out("pbc_r3_tpt_cv_repeats.csv")):
        reps.append(tpt_postprocess())
    rep = pd.concat(reps, ignore_index=True)
    rep.to_csv(out("pbc_r3_warning_cv_all_repeats.csv"), index=False)
    metrics = ["accuracy", "sensitivity", "specificity", "precision", "balanced_accuracy", "mcc", "timely_sensitivity",
               "ahead_sensitivity", "alarm_rate", "actionable_0", "actionable_90", "actionable_180", "actionable_365",
               "median_lead", "mean_lead_time", "ipcw_accuracy", "ipcw_sensitivity", "ipcw_specificity", "ipcw_precision",
               "ipcw_balanced_accuracy", "ipcw_timely_sensitivity", "ipcw_alarm_rate", "ipcw_event_share", "splits", "tci",
               "rules", "max_path", "mean_path", "repeated_rules", "expanded_splits", "open_defer_cells", "uncovered",
               "unavailable", "seconds"]
    rep["alarm_rate"] = (rep["tp"] + rep["fp"]) / (rep["tp"] + rep["fp"] + rep["tn"] + rep["fn"])
    rows = []
    for (H, m), g in rep.groupby(["horizon_days", "model"], sort=False):
        row = {"horizon_days": H, "model": m, "n_repeats": len(g)}
        for c in metrics:
            if c in g:
                v = g[c].astype(float).dropna()
                if len(v):
                    row[f"{c}_mean"] = v.mean(); row[f"{c}_p2.5"] = v.quantile(0.025); row[f"{c}_p97.5"] = v.quantile(0.975)
        rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(out("pbc_r3_warning_cv_summary.csv"), index=False)
    pm = ["accuracy", "sensitivity", "specificity", "precision", "balanced_accuracy", "mcc", "timely_sensitivity",
          "alarm_rate", "actionable_0", "actionable_90", "actionable_180", "actionable_365", "median_lead",
          "ipcw_sensitivity", "ipcw_specificity", "ipcw_precision", "ipcw_balanced_accuracy", "ipcw_timely_sensitivity"]
    prs = []
    for H, gH in rep.groupby("horizon_days"):
        w = gH.set_index(["repeat", "model"])[pm].astype(float).unstack("model")
        for c in pm:
            for other in [m for m in w[c].columns if m != "tcdt"]:
                d = (w[c]["tcdt"] - w[c][other]).dropna()
                if len(d) == 0:
                    continue
                prs.append({"horizon_days": H, "metric": c, "comparison": f"tcdt - {other}", "mean_difference": d.mean(),
                            "p2.5": d.quantile(0.025), "p97.5": d.quantile(0.975),
                            "share_of_repeats_positive": float((d > 0).mean()), "n_repeats": len(d)})
    pd.DataFrame(prs).to_csv(out("pbc_r3_warning_cv_paired.csv"), index=False)
    return summ


def summarise_capacity():
    rep = pd.read_csv(out("pbc_r3_capacity_repeats.csv"))
    taus = pd.read_csv(out("pbc_r3_capacity_taus.csv"))
    metrics = ["alarm_rate", "sensitivity", "precision", "specificity", "timely_sensitivity", "ahead_sensitivity",
               "actionable_0", "actionable_90", "actionable_180", "actionable_365", "median_lead", "mean_flag_stage"]
    rows = []
    for (cap, m), g in rep.groupby(["capacity", "model"], sort=False):
        row = {"capacity": cap, "model": m, "n_repeats": len(g),
               "tau_median": taus[(taus.capacity == cap) & (taus.model == m)]["tau"].median(),
               "tau_min": taus[(taus.capacity == cap) & (taus.model == m)]["tau"].min(),
               "tau_max": taus[(taus.capacity == cap) & (taus.model == m)]["tau"].max(),
               "inner_cv_alarm_rate_mean": taus[(taus.capacity == cap) & (taus.model == m)]["cv_alarm_rate"].mean()}
        for c in metrics:
            v = g[c].astype(float).dropna()
            if len(v):
                row[f"{c}_mean"] = v.mean(); row[f"{c}_p2.5"] = v.quantile(0.025); row[f"{c}_p97.5"] = v.quantile(0.975)
        rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(out("pbc_r3_capacity_summary.csv"), index=False)
    prs = []
    for cap, gc in rep.groupby("capacity"):
        w = gc.set_index(["repeat", "model"])[metrics].astype(float).unstack("model")
        for c in metrics:
            for other in [m for m in w[c].columns if m != "tcdt"]:
                d = (w[c]["tcdt"] - w[c][other]).dropna()
                if len(d) == 0:
                    continue
                prs.append({"capacity": cap, "metric": c, "comparison": f"tcdt - {other}", "mean_difference": d.mean(),
                            "p2.5": d.quantile(0.025), "p97.5": d.quantile(0.975),
                            "share_of_repeats_positive": float((d > 0).mean()), "n_repeats": len(d)})
    pd.DataFrame(prs).to_csv(out("pbc_r3_capacity_paired.csv"), index=False)
    return summ


def run_summary():
    summ_h, _ = summarise_hazard_cv()
    figure_hazard_cv(summ_h, out("pbc_r3_fig_hazard_cv"))
    summarise_warning()
    if os.path.exists(out("pbc_r3_capacity_repeats.csv")):
        summarise_capacity()
    print("[summary] done")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    {"hazard": run_hazard, "hazard_cv": run_hazard_cv, "warning_cv": run_warning_cv, "check": check_old_policies,
     "export_tpt": export_tpt, "tpt": run_tpt, "capacity": run_capacity, "summary": run_summary}[cmd]()
