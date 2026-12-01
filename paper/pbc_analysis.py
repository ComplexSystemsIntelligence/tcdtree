#!/usr/bin/env python3
"""pbc_analysis.py -- temporally consistent decision tree (TCDT) on the Mayo Clinic
primary biliary cirrhosis sequential data (pbcseq; Murtaugh et al., 1994).

Runs start to finish from the public copy of the data:
    python pbc_analysis.py
Needs tcdt.py in the same directory (numpy, pandas, scipy, scikit-learn, matplotlib).
All seeds are fixed; the number of worker processes (env PBC_JOBS) does not change
any result.  Outputs are written to the current directory (or env PBC_OUT).

Design (fixed before any model was fitted)
  object          patient
  decision times  t1 = day 0 (enrolment), t2 = 365, t3 = 730, t4 = 1095
  risk set at tk  futime > tk
  features at tk  last recorded value at a visit with day <= tk of ascites, hepato,
                  spiders, edema, log bili, albumin, log alk.phos, log ast, platelet,
                  protime, histologic stage; plus age at enrolment
  warning target  death within H = 1826 days of enrolment (unresolved if censored or
                  transplanted before H -> excluded)
  hazard target   death in (tk, tk+1], t5 = 1460; censored/transplanted inside the
                  interval -> removed from that stage's risk set
  parameters      Params(alpha=0.05, minsplit=20, minbucket=7, maxdepth=2, tau=0.5)
  validation      50 x 5-fold repeated stratified cross-validation, predictions pooled
                  within a repeat, median imputation fitted on the training fold
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import hashlib, io, json, sys, time, urllib.request, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tcdt  # noqa: E402

# ----------------------------------------------------------------------------
# 0. Configuration
# ----------------------------------------------------------------------------
URL = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/survival/pbcseq.csv"
SUPPLIED = os.path.join(HERE, "pbcseq_supplied.csv")       # export from R survival 3.8 (optional)
DATA_SHA256 = "bda29f881cffe1af151ef58998ea246518ed45806f30be5b64c214d698f3806d"   # of the table written with 10 significant digits
OUT = os.environ.get("PBC_OUT", ".")
N_JOBS = int(os.environ.get("PBC_JOBS", min(8, os.cpu_count() or 1)))

T = [0, 365, 730, 1095]                 # decision times (days since enrolment)
K = len(T)
T_END = T + [1460]                      # ends of the hazard intervals
YEAR = 365.25
H_DAYS = {4: 1461, 5: 1826, 6: 2191}    # horizons in days
BINARY = ["ascites", "hepato", "spiders"]
RAW_TV = ["ascites", "hepato", "spiders", "edema", "bili", "chol", "albumin", "alk.phos",
          "ast", "platelet", "protime", "stage"]
FEATURES = ["age", "ascites", "hepato", "spiders", "edema", "log_bili", "albumin", "log_alkphos",
            "log_ast", "platelet", "protime", "histo_stage"]
LABEL = {"age": "age (years)", "ascites": "ascites", "hepato": "hepatomegaly", "spiders": "spider angiomata",
         "edema": "edema score", "log_bili": "ln bilirubin (mg/dl)", "albumin": "albumin (g/dl)",
         "log_alkphos": "ln alkaline phosphatase (U/l)", "log_ast": "ln AST (U/ml)",
         "platelet": "platelets (1000/ml)", "protime": "prothrombin time (s)",
         "histo_stage": "histologic stage", "log_chol": "ln cholesterol (mg/dl)"}
PAR = dict(alpha=0.05, minsplit=20, minbucket=7, maxdepth=2, tau=0.5)
REPEATS, FOLDS, SEED = int(os.environ.get("PBC_REPEATS", "50")), 5, 1      # 50 repeats is the design value
BOOT, BOOT_SEED = int(os.environ.get("PBC_BOOT", "500")), 2026
MODELS = ("tcdt", "landmark", "filtered", "retro", "stage1", "logit", "forest", "majority")
EXTRA = "retro_lastobs"                 # supplementary policy, not part of tcdt.run_policies
METRICS = ["accuracy", "sensitivity", "specificity", "precision", "f1", "balanced_accuracy", "mcc",
           "timely_sensitivity", "ahead_sensitivity", "mean_flag_stage", "splits", "tci", "relevant_splits", "questions"]


def out(name: str) -> str:
    return os.path.join(OUT, name)


# ----------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------
def fingerprint(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.to_csv(index=False, float_format="%.10g").encode()).hexdigest()


def load_data() -> pd.DataFrame:
    """Download pbcseq from the public Rdatasets mirror and verify it."""
    raw = urllib.request.urlopen(URL, timeout=120).read()
    df = pd.read_csv(io.BytesIO(raw))
    df = df.drop(columns=[c for c in ("rownames", "Unnamed: 0") if c in df.columns])
    assert df.shape == (1945, 19) and df["id"].nunique() == 312, df.shape
    assert fingerprint(df) == DATA_SHA256, "public pbcseq differs from the analysed table"
    if os.path.exists(SUPPLIED):                     # the file exported from R survival 3.8
        sup = pd.read_csv(SUPPLIED)
        assert list(sup.columns) == list(df.columns) and len(sup) == len(df)
        num = [c for c in df.columns if c != "sex"]
        a, b = df[num].to_numpy(float), sup[num].to_numpy(float)
        assert (np.isnan(a) == np.isnan(b)).all() and (df["sex"] == sup["sex"]).all()
        dev = float(np.nanmax(np.abs(a - b)))
        assert dev < 1e-9, dev                       # identical up to the printing of doubles
        assert fingerprint(sup) == DATA_SHA256
        df.attrs["check"] = f"the supplied export (identical up to the printing of doubles, largest difference {dev:.1e}) and a SHA-256 fingerprint"
        print(f"[data] public table equals the supplied file (max abs difference {dev:.1e})")
    else:
        df.attrs["check"] = "a SHA-256 fingerprint of the supplied export"
        print("[data] supplied file not present; public table verified by SHA-256 only")
    assert (df.groupby("id")["day"].min() == 0).all() and (df["day"] <= df["futime"]).all()
    return df


def baseline(df: pd.DataFrame) -> pd.DataFrame:
    b = df.groupby("id")[["futime", "status", "age", "trt", "sex"]].first()
    assert len(b) == 312
    return b


def stage_tables(df: pd.DataFrame, features=FEATURES, risk_set_only: bool = True):
    """X[k-1]: last recorded value at a visit with day <= t_k (index = patient id).
    risk_set_only=True keeps the patients with futime > t_k."""
    b = baseline(df)
    X = []
    for t in T:
        v = df[df["day"] <= t].sort_values(["id", "day"])
        last = v.groupby("id")[RAW_TV].last()        # GroupBy.last skips missing values
        x = pd.DataFrame(index=b.index)
        x["age"] = b["age"]
        for c in ("ascites", "hepato", "spiders", "edema", "albumin", "platelet", "protime"):
            x[c] = last[c]
        x["log_bili"] = np.log(last["bili"]); x["log_alkphos"] = np.log(last["alk.phos"])
        x["log_ast"] = np.log(last["ast"]); x["log_chol"] = np.log(last["chol"])
        x["histo_stage"] = last["stage"]
        x = x[list(features)].astype(float)
        X.append(x[b["futime"] > t] if risk_set_only else x)
    return X


def warning_target(b: pd.DataFrame, H: int, transplant_is_event: bool = False):
    """y = 1: event within H days; y = 0: followed beyond H.  Returns (y, unresolved ids)."""
    ev = b["status"].isin([1, 2] if transplant_is_event else [2]) & (b["futime"] <= H)
    resolved = ev | (b["futime"] > H)
    return ev[resolved].astype(int), b.index[~resolved]


def impute(X, train_ids):
    """Fill the gaps of every stage table with the median of the training objects."""
    train_ids = pd.Index(train_ids)
    return [x.fillna(x.loc[x.index.intersection(train_ids)].median()) for x in X]


# ----------------------------------------------------------------------------
# 2. Repeated cross-validation with imputation inside the folds
#    (same pooling as tcdt.repeated_cv; the loop is re-implemented only to
#    fit the imputation on the training fold)
# ----------------------------------------------------------------------------
def _pooled_row(r, name, p, y, last, extra):
    yy = y.loc[p.index]
    row = {"repeat": r, "model": name, **tcdt.classification_metrics(yy, p["pred"]),
           **tcdt.timeliness_metrics(yy, p["pred"], p["stage"], last.loc[p.index])}
    for k in range(1, K + 1):
        row[f"events_flagged_t{k}"] = int(((yy == 1) & (p["pred"] == 1) & (p["stage"] == k)).sum())
        row[f"false_alarms_t{k}"] = int(((yy == 0) & (p["pred"] == 1) & (p["stage"] == k)).sum())
    ex = pd.DataFrame(extra)
    for c in tcdt.EXTRA_COLUMNS:
        row[c] = ex[c].astype(float).mean() if c in ex else np.nan
    return row


def _cv_repeat(args):
    X, y, par_kw, r, seed, folds, models, Xlast = args
    from sklearn.model_selection import StratifiedKFold
    warnings.filterwarnings("ignore")
    par = tcdt.Params(**par_kw)
    ids = X[0].index
    last = tcdt.last_stage_of(X)
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed + r)
    pooled, extra = {}, {}
    for tr, te in skf.split(ids, y.loc[ids]):
        Xi = impute(X, ids[tr])
        res, preds = tcdt.run_policies(Xi, y, ids[tr], ids[te], par, models=models, seed=seed + r,
                                       return_predictions=True)
        for name, p in preds.items():
            pooled.setdefault(name, []).append(p)
        for _, row in res.iterrows():
            extra.setdefault(row["model"], []).append({k: row.get(k) for k in tcdt.EXTRA_COLUMNS})
        if Xlast is not None:                         # supplementary: last-observation retrospective table
            R = pd.concat([x.add_suffix(f"@t{k}") for k, x in enumerate(impute(Xlast, ids[tr]), start=1)], axis=1)
            depth = None if par.maxdepth is None else par.maxdepth * K
            tree = tcdt.SingleTree(par, depth).fit(R.loc[ids[tr]], y)
            risk = tree.predict_risk(R.loc[ids[te]])
            pooled.setdefault(EXTRA, []).append(pd.DataFrame({"pred": (risk >= par.tau).astype(int), "stage": K}))
            extra.setdefault(EXTRA, []).append({"splits": tree.n_splits(),
                                                "tci": tcdt.tci(tree.root, tcdt.time_of_retrospective)})
    return [_pooled_row(r, name, pd.concat(parts), y, last, extra[name]) for name, parts in pooled.items()]


def repeated_cv(X, y, par_kw, repeats=REPEATS, folds=FOLDS, seed=SEED, models=MODELS, Xlast=None,
                pool: ProcessPoolExecutor = None) -> pd.DataFrame:
    jobs = [(X, y, par_kw, r, seed, folds, models, Xlast) for r in range(repeats)]
    res = pool.map(_cv_repeat, jobs) if pool is not None else map(_cv_repeat, jobs)
    return pd.DataFrame([row for rows in res for row in rows])


def summarise(rep: pd.DataFrame, metrics=METRICS) -> pd.DataFrame:
    rows = []
    for model, g in rep.groupby("model", sort=False):
        for m in metrics:
            v = g[m].astype(float).dropna()
            rows.append({"model": model, "metric": m, "mean": v.mean() if len(v) else np.nan,
                         "sd": v.std(ddof=1) if len(v) > 1 else np.nan,
                         "p2.5": v.quantile(0.025) if len(v) else np.nan,
                         "p97.5": v.quantile(0.975) if len(v) else np.nan, "n_repeats": len(v)})
    return pd.DataFrame(rows)


def paired_differences(rep: pd.DataFrame, focal: str = "tcdt") -> pd.DataFrame:
    """TCDT minus every other policy, repeat by repeat (same folds in both)."""
    metrics = ["accuracy", "sensitivity", "specificity", "balanced_accuracy", "mcc", "timely_sensitivity",
               "ahead_sensitivity"]
    wide = rep.set_index(["repeat", "model"])[metrics].astype(float).unstack("model")
    rows = []
    for m in metrics:
        for other in [c for c in wide[m].columns if c != focal]:
            d = (wide[m][focal] - wide[m][other]).dropna()
            if len(d) == 0:
                continue
            rows.append({"metric": m, "comparison": f"{focal} - {other}", "mean_difference": d.mean(),
                         "sd": d.std(ddof=1), "p2.5": d.quantile(0.025), "p97.5": d.quantile(0.975),
                         "share_of_repeats_positive": float((d > 0).mean()), "n_repeats": len(d)})
    return pd.DataFrame(rows)


def check_cv_loop(X, y, par_kw):
    """On a table without gaps the loop above must reproduce tcdt.repeated_cv exactly."""
    Xc = impute(X, X[0].index)
    models = ("tcdt", "landmark", "filtered", "retro", "stage1", "logit", "majority")
    a = repeated_cv(Xc, y, par_kw, repeats=2, models=models)
    b = tcdt.repeated_cv(Xc, y, tcdt.Params(**par_kw), folds=FOLDS, repeats=2, seed=SEED, models=models)
    pd.testing.assert_frame_equal(a[b.columns].reset_index(drop=True), b.reset_index(drop=True), check_dtype=False)
    print("[check] CV loop reproduces tcdt.repeated_cv on a complete table")


# ----------------------------------------------------------------------------
# 3. Tree on all resolved patients and bootstrap stability of its split variables
# ----------------------------------------------------------------------------
def split_nodes(tree: tcdt.TCDT):
    return [n for n in tree.nodes() if n.kind == "split"]


def bootstrap_stability(X, y, par_kw, n_boot=BOOT, seed=BOOT_SEED, mode="warning") -> pd.DataFrame:
    """Refit the tree on n_boot bootstrap samples of patients (drawn with replacement,
    medians re-estimated in each sample) and record the split variables per decision time."""
    rng = np.random.default_rng(seed)
    ids = X[0].index.to_numpy()
    feats = list(X[0].columns)
    any_use = np.zeros((K, len(feats))); root_use = np.zeros((K, len(feats)))
    n_split = np.zeros((n_boot, K)); count = np.zeros((K, len(feats)))
    for b in range(n_boot):
        draw = rng.choice(ids, size=len(ids), replace=True)
        new = pd.Index([f"b{i:04d}" for i in range(len(draw))])
        Xb = []
        for x in X:
            keep = np.isin(draw, x.index.to_numpy())
            xb = x.loc[draw[keep]].copy(); xb.index = new[keep]
            Xb.append(xb.fillna(xb.median()))
        if mode == "warning":
            yb = pd.Series(y.loc[draw].to_numpy(), index=new)
        else:
            yb = [pd.Series(yk.loc[draw[np.isin(draw, x.index.to_numpy())]].to_numpy(), index=xb.index)
                  for yk, x, xb in zip(y, X, Xb)]
        tree = tcdt.TCDT(tcdt.Params(**par_kw), mode=mode).fit(Xb, yb)
        seen, seen_root = set(), set()
        for nd in split_nodes(tree):
            j = feats.index(nd.feature)
            count[nd.stage - 1, j] += 1; n_split[b, nd.stage - 1] += 1
            seen.add((nd.stage - 1, j))
            if nd.depth == 0:
                seen_root.add((nd.stage - 1, j))
        for k, j in seen: any_use[k, j] += 1
        for k, j in seen_root: root_use[k, j] += 1
    rows = []
    for k in range(K):
        for j, f in enumerate(feats):
            rows.append({"decision_time": k + 1, "t_days": T[k], "variable": f,
                         "selection_frequency": any_use[k, j] / n_boot,
                         "first_split_frequency": root_use[k, j] / n_boot,
                         "mean_splits_on_variable": count[k, j] / n_boot})
        rows.append({"decision_time": k + 1, "t_days": T[k], "variable": "(any split)",
                     "selection_frequency": float((n_split[:, k] > 0).mean()),
                     "first_split_frequency": np.nan, "mean_splits_on_variable": float(n_split[:, k].mean())})
    return pd.DataFrame(rows)


def rule_text(tree: tcdt.TCDT) -> str:
    def fmt(f, thr, left):
        op = "<=" if left else ">"
        if f.startswith("log_"):
            return f"{LABEL[f]} {op} {thr:.3f} [= {np.exp(thr):.3g} on the original scale]"
        return f"{LABEL.get(f, f)} {op} {thr:.4g}"
    return tree.to_text(fmt=fmt)


# ----------------------------------------------------------------------------
# 4. Hazard mode
# ----------------------------------------------------------------------------
def hazard_data(df: pd.DataFrame, features=FEATURES):
    """Stage tables and targets of the hazard mode on all patients.
    Returns X (risk sets without the patients censored/transplanted inside the
    interval), y (death inside the interval) and a table of counts."""
    b = baseline(df)
    Xall = stage_tables(df, features)
    X, Y, rows = [], [], []
    for k in range(K):
        lo, hi = T_END[k], T_END[k + 1]
        at_risk = b.index[b["futime"] > lo]
        inside = b.loc[at_risk, "futime"] <= hi
        death = inside & (b.loc[at_risk, "status"] == 2)
        cens = inside & (b.loc[at_risk, "status"] == 0)
        tx = inside & (b.loc[at_risk, "status"] == 1)
        keep = at_risk[~(cens | tx)]
        X.append(Xall[k].loc[keep]); Y.append(death.loc[keep].astype(int))
        rows.append({"decision_time": k + 1, "t_days": lo, "interval_end": hi, "at_risk": len(at_risk),
                     "deaths_in_interval": int(death.sum()), "censored_in_interval": int(cens.sum()),
                     "transplanted_in_interval": int(tx.sum()), "hazard_risk_set": len(keep)})
    return X, Y, pd.DataFrame(rows)


def kaplan_meier(time, event, at):
    """Kaplan-Meier survival probabilities at the times `at` (computed by hand)."""
    time, event = np.asarray(time, float), np.asarray(event, bool)
    s, res, grid = 1.0, [], np.unique(time[event])
    surv = []
    for u in grid:
        n = (time >= u).sum(); d = ((time == u) & event).sum()
        s *= 1.0 - d / n
        surv.append(s)
    surv = np.asarray(surv)
    for a in np.atleast_1d(at):
        j = np.searchsorted(grid, a, side="right") - 1
        res.append(1.0 if j < 0 else surv[j])
    return np.asarray(res)


def km_curve(time, event):
    """Step function of the Kaplan-Meier estimator: arrays (t, S) starting at (0, 1)."""
    time, event = np.asarray(time, float), np.asarray(event, bool)
    grid = np.unique(time[event])
    s, ts, ss = 1.0, [0.0], [1.0]
    for u in grid:
        s *= 1.0 - ((time == u) & event).sum() / (time >= u).sum()
        ts.append(u); ss.append(s)
    return np.asarray(ts), np.asarray(ss)


def hazard_paths(tree: tcdt.TCDT):
    """Every leaf of the hazard tree with its rule, hazard and the survival along its path."""
    rows = []
    def rec(nd, conds, surv, path):
        if nd.kind == "split":
            rec(nd.left, conds + [(nd.stage, nd.feature, "<=", nd.threshold)], surv, path)
            rec(nd.right, conds + [(nd.stage, nd.feature, ">", nd.threshold)], surv, path)
            return
        s_end = surv * (1.0 - nd.risk)
        rule = " & ".join(f"[t{st}] {f} {op} {thr:.4g}" for st, f, op, thr in conds) or "(all)"
        rows.append({"decision_time": nd.stage, "t_days": T[nd.stage - 1], "interval_end": T_END[nd.stage],
                     "leaf": nd.id, "path": "-".join(map(str, path + [nd.id])), "rule": rule,
                     "n": nd.n, "deaths": nd.n_pos, "hazard": nd.risk,
                     "survival_at_start": surv, "survival_at_end": s_end, "n_at_risk_next": nd.n_next})
        if nd.cont is not None:
            rec(nd.cont, conds, s_end, path + [nd.id])
    rec(tree.root, [], 1.0, [])
    return pd.DataFrame(rows)


SHORT = {"age": "age", "ascites": "ascites", "hepato": "hepatomegaly", "spiders": "spiders", "edema": "edema",
         "log_bili": "bilirubin", "albumin": "albumin", "log_alkphos": "alk. phos.", "log_ast": "AST",
         "platelet": "platelets", "protime": "prothrombin time", "histo_stage": "histologic stage",
         "log_chol": "cholesterol"}
UNIT = {"age": " y", "log_bili": " mg/dl", "albumin": " g/dl", "protime": " s", "log_chol": " mg/dl"}


def short_condition(feature, op, thr) -> str:
    if feature in BINARY:
        return ("no " if op == "<=" else "") + SHORT[feature]
    val = np.exp(thr) if feature.startswith("log_") else thr
    return f"{SHORT[feature]} {'≤' if op == '<=' else '>'} {val:.4g}{UNIT.get(feature, '')}"


def stage1_groups(tree: tcdt.TCDT, X1: pd.DataFrame):
    """Stage-1 leaves of a tree: {leaf id: (label, member ids)} for the rows of X1."""
    labels = {}
    def rec(nd, conds):
        if nd.kind == "split":
            rec(nd.left, conds + [short_condition(nd.feature, "<=", nd.threshold)])
            rec(nd.right, conds + [short_condition(nd.feature, ">", nd.threshold)])
        else:
            labels[nd.id] = ", ".join(conds) or "all patients"
    rec(tree.root, [])
    members = tcdt.assign(tree.root, X1)
    return {lid: (labels[lid], X1.index[idx]) for lid, idx in members.items()}


def hazard_vs_km(tree, Xh, Yh, b, X1_all) -> pd.DataFrame:
    """Survival implied by the hazard tree within the stage-1 leaves (product of
    1 - pooled leaf hazard) against the Kaplan-Meier estimator of the same patients."""
    Hz = tree.hazards(Xh)
    rows = []
    groups = {"all": ("all patients", X1_all.index), **stage1_groups(tree, X1_all)}
    for gid, (label, ids) in groups.items():
        km = kaplan_meier(b.loc[ids, "futime"], b.loc[ids, "status"] == 2, T_END[1:])
        s = 1.0
        for k in range(K):
            at = Xh[k].index.intersection(ids)
            h_tree = float(Hz.loc[at, f"h{k + 1}"].mean()) if len(at) else 0.0
            d = int(Yh[k].loc[at].sum())
            assert len(at) == 0 or abs(h_tree - d / len(at)) < 1e-12   # pooled leaf hazards = d / n
            s *= 1.0 - h_tree
            rows.append({"group": gid, "group_rule": label, "n_group": len(ids), "decision_time": k + 1,
                         "interval_end": T_END[k + 1], "at_risk": len(at), "deaths": d, "pooled_hazard": h_tree,
                         "survival_tree": s, "survival_km": km[k], "difference": s - km[k]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 5. Figures
# ----------------------------------------------------------------------------
STYLE = {  # model: (label, colour, marker, line width, z-order)
    "tcdt": ("TCDT (temporally consistent tree)", "#0072B2", "o", 2.0, 6),
    "landmark": ("landmark trees, cascade", "#56B4E9", "s", 1.0, 4),
    "stage1": ("enrolment tree only", "#8C8C8C", "^", 1.0, 3),
    "logit": ("logistic regression, cascade", "#009E73", "D", 1.0, 4),
    "forest": ("random forest, cascade", "#7A5195", "v", 1.0, 4),
    "retro": ("retrospective tree", "#E69F00", "X", 1.0, 5),
    "retro_lastobs": ("retrospective tree, last-observation table", "#C4762B", "P", 1.0, 5),
}
GROUP_COLOURS = ["#0072B2", "#E69F00", "#B2182B", "#009E73", "#7A5195", "#8C8C8C"]


def set_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "axes.titlelocation": "left",
        "legend.fontsize": 7, "legend.frameon": False, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "axes.linewidth": 0.6, "axes.spines.right": False, "axes.spines.top": False,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "lines.linewidth": 1.2, "patch.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.dpi": 300, "figure.dpi": 200})


def panel_letter(ax, letter):
    ax.text(-0.14, 1.06, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def figure_timing(rep: pd.DataFrame, n_events: int, path: str):
    """Flagging time versus accuracy of the early-warning policies (cross-validated)."""
    import matplotlib.pyplot as plt
    set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.32})
    years = np.arange(K)
    for m, (label, col, mk, lw, z) in STYLE.items():
        g = rep[rep["model"] == m]
        if g.empty:
            continue
        if m.startswith("retro"):            # one decision at t_K: in time only if the patient is still at risk
            cum = np.r_[np.zeros(K - 1), g["timely_sensitivity"].mean()]
            ax1.plot(years, cum, color=col, lw=lw, marker=mk, ms=4, zorder=z, drawstyle="steps-post")
            ax1.plot([years[-1] + 0.12], [g["sensitivity"].mean()], ls="none", marker=mk, ms=5, mfc="white",
                     mec=col, mew=0.9, zorder=z)
        else:
            cum = np.cumsum([g[f"events_flagged_t{k}"].mean() for k in range(1, K + 1)]) / n_events
            ax1.plot(years, cum, color=col, lw=lw, marker=mk, ms=4 if m != "tcdt" else 5, zorder=z)
        x = g["mean_flag_stage"].astype(float) - 1.0
        yv = g["balanced_accuracy"].astype(float)
        ax2.errorbar(x.mean(), yv.mean(),
                     xerr=[[x.mean() - x.quantile(0.025)], [x.quantile(0.975) - x.mean()]],
                     yerr=[[yv.mean() - yv.quantile(0.025)], [yv.quantile(0.975) - yv.mean()]],
                     color=col, marker=mk, ms=5 if m != "tcdt" else 6.5, lw=0.8, capsize=0, zorder=z, label=label)
    ax1.set_xticks(years); ax1.set_xlim(-0.15, K - 1 + 0.25); ax1.set_ylim(-0.03, 1.0)
    ax1.set_xlabel("decision time (years since enrolment)")
    ax1.set_ylabel("share of deaths flagged by this time")
    ax1.set_title("Deaths flagged while the patient is still followed")
    ax2.set_xlim(-0.2, K - 1 + 0.2); ax2.set_xticks(years)
    ax2.set_xlabel("mean time of a correct alarm (years)")
    ax2.set_ylabel("balanced accuracy")
    ax2.set_title("Accuracy against the time of the alarm")
    ax2.margins(y=0.08)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, marker=mk, ms=4.5, lw=lw) for m, (_, c, mk, lw, _) in STYLE.items()
               if (rep["model"] == m).any()]
    labels = [lab for m, (lab, *_) in STYLE.items() if (rep["model"] == m).any()]
    handles.append(Line2D([], [], ls="none", marker="X", ms=5, mfc="white", mec="#555555", mew=0.9))
    labels.append("retrospective trees: all flagged deaths, including alarms after the death")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, handletextpad=0.5,
               columnspacing=1.5)
    panel_letter(ax1, "a"); panel_letter(ax2, "b")
    fig.savefig(path)
    plt.close(fig)
    return fig


def figure_hazard(tree, paths: pd.DataFrame, cmp: pd.DataFrame, b, X1_all, path: str):
    """Path-specific survival of the hazard tree against Kaplan-Meier curves."""
    import matplotlib.pyplot as plt
    set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True, gridspec_kw={"wspace": 0.08})
    groups = stage1_groups(tree, X1_all)
    colour = {lid: GROUP_COLOURS[i % len(GROUP_COLOURS)] for i, lid in enumerate(groups)}
    yrs = np.asarray(T_END) / 365.0
    for lid, (label, ids) in groups.items():
        t, s = km_curve(b.loc[ids, "futime"], b.loc[ids, "status"] == 2)
        keep = t <= T_END[-1]
        t, s = np.r_[t[keep], T_END[-1]], np.r_[s[keep], s[keep][-1]]
        ax1.step(t / 365.0, s, where="post", color=colour[lid], lw=1.0, alpha=0.9)
        c = cmp[cmp["group"] == lid]
        ax1.plot(yrs, np.r_[1.0, c["survival_tree"]], ls="none", marker="o", ms=4.5, mfc="white", mec=colour[lid],
                 mew=1.1, zorder=5)
    ax1.plot([], [], color="#555555", lw=1.0, label="Kaplan-Meier estimate")
    ax1.plot([], [], ls="none", marker="o", ms=4.5, mfc="white", mec="#555555", mew=1.1,
             label="hazard tree: product of (1 − leaf hazard)")
    ax1.legend(loc="lower left", handletextpad=0.5)
    ax1.set_title("Enrolment groups: tree against Kaplan-Meier")
    ax1.set_xlabel("years since enrolment"); ax1.set_ylabel("probability of surviving")
    # panel b: every root-to-leaf path
    term = paths[paths["decision_time"] == K].copy()
    ends = []
    for _, leaf in term.iterrows():
        ids_path = [int(i) for i in leaf["path"].split("-")]
        seg = paths.set_index("leaf").loc[ids_path]
        s = np.r_[1.0, seg["survival_at_end"].to_numpy()]
        col = colour[ids_path[0]]
        ax2.plot(yrs, s, color=col, lw=0.9, marker="o", ms=2.5, alpha=0.9)
        ends.append((s[-1], col, int(leaf["n"])))
    ends.sort(key=lambda e: e[0])
    ypos, gap = [], 0.062
    for s_end, _, _ in ends:                       # spread the end labels
        ypos.append(s_end if not ypos else max(s_end, ypos[-1] + gap))
    shift = max(0.0, ypos[-1] - 1.0)
    for (s_end, col, n), yp in zip(ends, ypos):
        ax2.annotate(f"{s_end:.2f} (n = {n})", xy=(4.0, s_end), xytext=(4.22, yp - shift), color=col, fontsize=6,
                     va="center", ha="left", arrowprops=dict(arrowstyle="-", lw=0.4, color=col, shrinkA=0, shrinkB=1))
    ax2.set_title("Every path of the hazard tree")
    ax2.set_xlabel("years since enrolment")
    for ax in (ax1, ax2):
        ax.set_xticks(range(5)); ax.set_ylim(0.0, 1.03)
    ax1.set_xlim(-0.1, 4.15); ax2.set_xlim(-0.1, 5.0)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=colour[lid], lw=1.6) for lid in groups],
               [f"{label} (n = {len(ids)})" for label, ids in groups.values()], loc="upper center",
               bbox_to_anchor=(0.5, 0.0), ncol=len(groups), handletextpad=0.5, columnspacing=1.5,
               title="Group formed at enrolment (first decision time of the hazard tree)", title_fontsize=7)
    panel_letter(ax1, "a"); ax2.text(-0.04, 1.06, "b", transform=ax2.transAxes, fontsize=10, fontweight="bold",
                                     va="bottom", ha="left")
    fig.savefig(path)
    plt.close(fig)
    return fig


# ----------------------------------------------------------------------------
# 6. Population table
# ----------------------------------------------------------------------------
def population_table(df, hz_counts) -> pd.DataFrame:
    b = baseline(df)
    rows = []
    add = lambda block, k, item, value: rows.append(
        {"block": block, "decision_time": k, "t_days": (T[k - 1] if k else np.nan), "item": item, "value": value})
    add("cohort", 0, "patients", len(b)); add("cohort", 0, "visits", len(df))
    add("cohort", 0, "deaths", int((b.status == 2).sum())); add("cohort", 0, "transplants", int((b.status == 1).sum()))
    add("cohort", 0, "censored", int((b.status == 0).sum()))
    add("cohort", 0, "median_follow_up_days", float(b.futime.median()))
    Xc = stage_tables(df, FEATURES + ["log_chol"])
    for k in range(1, K + 1):
        r = hz_counts.iloc[k - 1]
        for item in ("at_risk", "deaths_in_interval", "censored_in_interval", "transplanted_in_interval",
                     "hazard_risk_set"):
            add("risk_set", k, item if item == "at_risk" else f"{item}_({T[k - 1]},{int(r['interval_end'])}]", int(r[item]))
        v = df[df["day"] <= T[k - 1]].groupby("id")["day"].max().loc[Xc[k - 1].index]
        add("risk_set", k, "days_since_last_visit_median", float((T[k - 1] - v).median()))
        add("risk_set", k, "days_since_last_visit_p90", float((T[k - 1] - v).quantile(0.9)))
        for c in Xc[k - 1].columns:
            add("missing_after_carry_forward", k, c, float(Xc[k - 1][c].isna().mean()))
    for c in RAW_TV:
        add("missing_at_visits", 0, c, float(df[c].isna().mean()))
    for H in (5, 4, 6):
        for tx in (False, True):
            if tx and H != 5:
                continue
            y, unres = warning_target(b, H_DAYS[H], tx)
            name = f"warning_H{H}" + ("_transplant_event" if tx else "")
            add(name, 0, "resolved", len(y)); add(name, 0, "events", int(y.sum()))
            add(name, 0, "unresolved_censored_before_H", int((b.loc[unres, "status"] == 0).sum()))
            add(name, 0, "unresolved_transplanted_before_H", int((b.loc[unres, "status"] == 1).sum()))
            for k in range(1, K + 1):
                at = Xc[k - 1].index.intersection(y.index)
                add(name, k, "resolved_at_risk", len(at)); add(name, k, "events_at_risk", int(y.loc[at].sum()))
    pop = pd.DataFrame(rows)
    assert pop[(pop.block == "risk_set") & (pop.decision_time == 1) & (pop.item == "at_risk")]["value"].item() == 312
    return pop


# ----------------------------------------------------------------------------
# 7. Main
# ----------------------------------------------------------------------------
CONFIGS = [  # label, horizon (years), transplant counted as event, parameter changes, with cholesterol
    ("primary", 5, False, {}, False),
    ("tau=0.3", 5, False, {"tau": 0.3}, False),
    ("tau=0.4", 5, False, {"tau": 0.4}, False),
    ("tau=0.6", 5, False, {"tau": 0.6}, False),
    ("tau=0.7", 5, False, {"tau": 0.7}, False),
    ("maxdepth=1", 5, False, {"maxdepth": 1}, False),
    ("minbucket=15", 5, False, {"minbucket": 15}, False),
    ("maxdepth=1, minbucket=15", 5, False, {"maxdepth": 1, "minbucket": 15}, False),
    ("H=4 years", 4, False, {}, False),
    ("H=6 years", 6, False, {}, False),
    ("transplant counted as event", 5, True, {}, False),
    ("with ln cholesterol", 5, False, {}, True),
]


def main():
    t_start = time.time()
    os.makedirs(OUT, exist_ok=True)
    df = load_data()
    b = baseline(df)

    # ---- population ------------------------------------------------------
    Xh, Yh, hz_counts = hazard_data(df)
    pop = population_table(df, hz_counts)
    pop.to_csv(out("pbc_population.csv"), index=False)
    miss_visit = df[RAW_TV].isna().mean()
    assert miss_visit["chol"] > 0.20                 # cholesterol is left out of the primary feature set
    print(f"[population] 312 patients; cholesterol missing at {miss_visit['chol']:.1%} of the visits -> excluded")

    # ---- warning mode: cross-validation and sensitivity analyses ---------
    y, unres = warning_target(b, H_DAYS[5])
    X = tcdt.subset(stage_tables(df), y.index)
    check_cv_loop(X, y, PAR)
    rep_primary, sens_rows = None, []
    with ProcessPoolExecutor(max_workers=N_JOBS) as pool:
        for label, H, tx, change, chol in CONFIGS:
            feats = FEATURES + (["log_chol"] if chol else [])
            yc, un = warning_target(b, H_DAYS[H], tx)
            Xc = tcdt.subset(stage_tables(df, feats), yc.index)
            Xl = tcdt.subset(stage_tables(df, feats, risk_set_only=False), yc.index)
            par_kw = {**PAR, **change}
            t0 = time.time()
            rep = repeated_cv(Xc, yc, par_kw, Xlast=Xl, pool=pool)
            print(f"[cv] {label}: n={len(yc)}, events={int(yc.sum())}, {time.time() - t0:.0f} s")
            if label == "primary":
                rep_primary = rep
            for model, g in rep.groupby("model", sort=False):
                row = {"config": label, "horizon_years": H, "transplant_is_event": tx, "with_cholesterol": chol,
                       "tau": par_kw["tau"], "maxdepth": par_kw["maxdepth"], "minbucket": par_kw["minbucket"],
                       "n": len(yc), "events": int(yc.sum()), "unresolved_excluded": len(un), "model": model}
                for m in METRICS:
                    v = g[m].astype(float).dropna()
                    row[f"{m}_mean"] = v.mean() if len(v) else np.nan
                    row[f"{m}_sd"] = v.std(ddof=1) if len(v) > 1 else np.nan
                sens_rows.append(row)
    rep_primary.to_csv(out("pbc_cv_repeats.csv"), index=False)
    flag_cols = [f"{a}_t{k}" for k in range(1, K + 1) for a in ("events_flagged", "false_alarms")]
    cvm = summarise(rep_primary, METRICS + ["mean_lead"] + flag_cols)
    cvm.insert(1, "source", np.where(cvm["model"] == EXTRA, "supplementary (not in the design)", "tcdt.run_policies"))
    cvm.to_csv(out("pbc_cv_metrics.csv"), index=False)
    pd.DataFrame(sens_rows).to_csv(out("pbc_sensitivity.csv"), index=False)
    paired_differences(rep_primary).to_csv(out("pbc_cv_paired.csv"), index=False)

    # ---- warning mode: tree on all resolved patients ---------------------
    Xi = impute(X, y.index)
    tree = tcdt.TCDT(tcdt.Params(**PAR)).fit(Xi, y)
    pr = tree.predict(Xi)
    app = {**tcdt.classification_metrics(y, pr["pred"]),
           **tcdt.timeliness_metrics(y, pr["pred"], pr["stage"], tcdt.last_stage_of(Xi))}
    head = [f"TCDT, warning mode, pbcseq: death within {H_DAYS[5]} days of enrolment",
            f"fitted on all {len(y)} resolved patients ({int(y.sum())} deaths); {tcdt.Params(**PAR)}",
            f"structure: {tree.summary()}",
            "apparent (resubstitution, optimistic) performance: " +
            ", ".join(f"{k}={app[k]:.3f}" for k in ("accuracy", "sensitivity", "specificity", "mcc", "ahead_sensitivity")) +
            f"; tp={app['tp']}, fp={app['fp']}, fn={app['fn']}, tn={app['tn']}",
            "decision times: t1 = day 0, t2 = 365, t3 = 730, t4 = 1095; thresholds of ln-variables are in ln units",
            "p = multiplicity-adjusted p-value of the split variable (0 means below machine precision)", ""]
    with open(out("pbc_tree.txt"), "w") as f:
        f.write("\n".join(head) + rule_text(tree) + "\n")
    meta = {"data": URL, "target": f"death within {H_DAYS[5]} days of enrolment", "n": int(len(y)),
            "events": int(y.sum()), "params": PAR, "decision_times_days": T, "features": FEATURES,
            "feature_labels": {k: LABEL[k] for k in FEATURES}, "summary": tree.summary(),
            "imputation_medians": [{c: float(v) for c, v in x.median().items() if x[c].isna().any()} for x in X]}
    with open(out("pbc_tree.json"), "w") as f:
        json.dump({"meta": meta, "tree": tcdt.tree_to_dict(tree.root)}, f, indent=1)

    # ---- bootstrap stability of the split variables ----------------------
    t0 = time.time()
    stab = bootstrap_stability(X, y, PAR)
    used = {(n.stage, n.feature) for n in split_nodes(tree)}
    stab["in_full_data_tree"] = [(k, v) in used for k, v in zip(stab["decision_time"], stab["variable"])]
    stab.to_csv(out("pbc_stability.csv"), index=False)
    print(f"[bootstrap] {BOOT} refits, {time.time() - t0:.0f} s")

    # ---- hazard mode on all patients -------------------------------------
    Xhi = [x.fillna(x.median()) for x in Xh]
    htree = tcdt.TCDT(tcdt.Params(**PAR), mode="hazard").fit(Xhi, Yh)
    paths = hazard_paths(htree)
    X1_all = stage_tables(df)[0]; X1_all = X1_all.fillna(Xh[0].median())
    cmp = hazard_vs_km(htree, Xhi, Yh, b, X1_all)
    # no splits: the product of (1 - hazard) must be the life-table estimate of the same risk sets
    h0 = tcdt.TCDT(tcdt.Params(**{**PAR, "maxdepth": 0}), mode="hazard").fit(Xhi, Yh)
    p0 = hazard_paths(h0)
    life = np.cumprod(1.0 - hz_counts["deaths_in_interval"].to_numpy() / hz_counts["hazard_risk_set"].to_numpy())
    assert len(p0) == K and np.allclose(p0["survival_at_end"].to_numpy(), life, rtol=0, atol=1e-12)
    km_all = kaplan_meier(b["futime"], b["status"] == 2, T_END[1:])
    try:                                             # second, independent Kaplan-Meier implementation
        from scipy.stats import ecdf, CensoredData
        ev = (b["status"] == 2).to_numpy()
        sf = ecdf(CensoredData.right_censored(b["futime"].to_numpy(float), ~ev)).sf.evaluate(T_END[1:])
        assert np.allclose(sf, km_all, rtol=0, atol=1e-12)
        print("[check] hand-coded Kaplan-Meier equals scipy.stats.ecdf on censored data")
    except ImportError:
        pass
    chk = pd.DataFrame({"decision_time": range(1, K + 1), "interval_end": T_END[1:],
                        "at_risk": hz_counts["hazard_risk_set"].to_numpy(), "deaths": hz_counts["deaths_in_interval"].to_numpy(),
                        "hazard_tree_maxdepth0": p0["hazard"].to_numpy(), "survival_tree_maxdepth0": p0["survival_at_end"].to_numpy(),
                        "survival_life_table": life, "abs_diff_tree_vs_life_table": np.abs(p0["survival_at_end"].to_numpy() - life),
                        "survival_km": km_all})
    paths.insert(0, "tree", "maxdepth=2")
    p0.insert(0, "tree", "maxdepth=0")
    pd.concat([paths, p0]).to_csv(out("pbc_hazard.csv"), index=False)
    cmp.to_csv(out("pbc_hazard_km.csv"), index=False)
    chk.to_csv(out("pbc_hazard_lifetable_check.csv"), index=False)
    with open(out("pbc_hazard_tree.txt"), "w") as f:
        f.write(f"TCDT, hazard mode, pbcseq: death in (t_k, t_k+1], all 312 patients; {tcdt.Params(**PAR)}\n"
                f"structure: {htree.summary()}\n\n" + rule_text(htree) + "\n")
    print(f"[hazard] max |tree - life table| (maxdepth=0) = {chk['abs_diff_tree_vs_life_table'].max():.1e}; "
          f"max |tree - KM| in the stage-1 groups = {cmp.loc[cmp.group != 'all', 'difference'].abs().max():.4f}")

    # ---- figures -----------------------------------------------------------
    figure_timing(rep_primary, int(y.sum()), out("pbc_fig_timing.png"))
    figure_hazard(htree, paths, cmp, b, X1_all, out("pbc_fig_hazard.png"))

    # ---- methods note ------------------------------------------------------
    write_methods(df, b, y, unres, pop, cvm, stab, cmp, chk, tree, htree)
    print(f"[done] {time.time() - t_start:.0f} s")


def write_methods(df, b, y, unres, pop, cvm, stab, cmp, chk, tree, htree):
    miss = pop[pop.block == "missing_after_carry_forward"]
    worst = miss[miss.item != "log_chol"].sort_values("value").iloc[-1]
    cens = int((b.loc[unres, "status"] == 0).sum()); tx = int((b.loc[unres, "status"] == 1).sum())
    hz = pop[pop.block == "risk_set"]
    rm = int(hz[hz.item.str.startswith(("censored_in", "transplanted_in"))]["value"].sum())
    stale = lambda item: float(hz[(hz.decision_time == K) & (hz.item == item)]["value"].iloc[0])
    text = f"""# TCDT on the Mayo Clinic PBC sequential data (pbcseq): methods note

**Data.** `pbcseq` (R package survival; Murtaugh et al., 1994): {len(df)} visits of {len(b)} patients. `pbc_analysis.py` downloads the public Rdatasets copy and checks it against {df.attrs.get("check", "a SHA-256 fingerprint")}.

**Design, fixed before any model was fitted.** The object is the patient; decision times are day 0, 365, 730 and 1095. The risk set at t_k holds the patients with follow-up beyond t_k ({", ".join(str(int(v)) for v in hz[hz.item == "at_risk"]["value"])}). Features known at t_k are age at enrolment and the last values recorded up to t_k of ascites, hepatomegaly, spiders, edema, ln bilirubin, albumin, ln alkaline phosphatase, ln AST, platelets, prothrombin time and histologic stage; treatment and sex are not used. After carry-forward at most {worst['value']:.1%} of a variable is missing ({worst['item']} at t{int(worst['decision_time'])}); the gaps are filled with the training-fold median. In warning mode the target is death within 1826 days of enrolment; {len(unres)} patients censored ({cens}) or transplanted ({tx}) earlier have no resolved target and are excluded, leaving {len(y)} patients and {int(y.sum())} deaths. Hazard mode uses all {len(b)} patients: the target is death in (t_k, t_k+1], the last interval ending at day 1460, and the {rm} patients censored or transplanted inside an interval leave that interval's risk set. Parameters were not tuned: alpha = 0.05, minsplit = 20, minbucket = 7, maxdepth = 2 per decision time, tau = 0.5. Validation is {REPEATS} x {FOLDS}-fold stratified cross-validation with test predictions pooled within a repeat; tables give mean, SD and 2.5/97.5 percentiles over repeats. Sensitivity runs vary tau (0.3 to 0.6), maxdepth (1, 2), minbucket (7, 15), the horizon (4, 6 years) and the event definition (transplant as event). Split-variable stability comes from {BOOT} bootstrap refits of the all-patient tree.

**Deviations from the design.**
1. Cholesterol is excluded because it is missing at {df['chol'].isna().mean():.1%} of the visits. After carry-forward only {miss[miss.item == 'log_chol']['value'].max():.1%} of patients lack a value, so the 20% rule would keep it under that reading; a sensitivity run includes it.
2. "Last recorded value" is the last non-missing value per variable, possibly from different visits.
3. The loop of `tcdt.repeated_cv` is re-implemented to impute inside the folds; on a complete table it reproduces `tcdt.repeated_cv` exactly.
4. A supplementary policy, `retro_lastobs`, was added: an unconstrained tree on a table that carries each patient's last observation forward regardless of the risk set, so it includes visits after the patient's last decision time.
5. Maxdepth and minbucket are also varied jointly; 4 and 6 years are 1461 and 2191 days.
6. Kaplan-Meier is computed by hand and checked against `scipy.stats.ecdf`. The all-patient trees and each bootstrap refit use the medians of their own fitting sample.
7. The data column `stage` is named `histo_stage`.

**Limits.** The cohort is small ({len(b)} patients, {int(y.sum())} events in warning mode): leaves hold few patients and the structure below the first split varies between resamples (see `pbc_stability.csv`). The data come from one centre and the 1970s and 1980s; the example illustrates the method and is no clinical prediction rule. Excluding unresolved patients conditions on follow-up and can bias the event share. Carried-forward values can be old: at t{K} the last visit lies a median of {stale('days_since_last_visit_median'):.0f} days back (90th percentile {stale('days_since_last_visit_p90'):.0f}). The hazard tree's leaf hazards are not cross-validated. Life-table and Kaplan-Meier estimates treat patients censored inside an interval differently (largest difference {cmp['difference'].abs().max():.3f}). Logistic regression is fitted on unscaled features, as in `tcdt.py`. The repeats reuse the same patients, so percentile ranges describe resampling variability, not sampling uncertainty.
"""
    n_words = len(text.split())
    assert n_words <= 600, n_words
    with open(out("pbc_methods.md"), "w") as f:
        f.write(text)
    print(f"[methods] {n_words} words")


if __name__ == "__main__":
    main()
