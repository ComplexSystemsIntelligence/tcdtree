#!/usr/bin/env python3
"""oulad_analysis.py -- Temporally consistent decision tree (TCDT) on the Open
University Learning Analytics Dataset (OULAD; Kuzilek, Hlosta & Zdrahal 2017,
CC-BY 4.0).

One script, start to finish: downloads the UCI archive, builds stage-wise
feature tables that use only records dated <= t_k, evaluates the early-warning
policies of tcdt.run_policies on a temporal hold-out (train 2013B/2013J/2014B,
test 2014J) with bootstrap intervals, runs 5x5 repeated stratified
cross-validation on the training presentations, the sensitivity analyses, the
hazard-mode tree, a leakage check, and writes every table and figure.

Requires tcdt.py next to this file, numpy, pandas, scipy, scikit-learn, joblib
and matplotlib.  Usage:  python oulad_analysis.py
Environment variables: OULAD_OUT (output folder, default '.'),
OULAD_DATA (cache folder for the zip, default './oulad_data'),
OULAD_JOBS (worker processes, default 5; results do not depend on it),
OULAD_CV_REPEATS (default 5, the design value; lower it only for a quick test).
"""
from __future__ import annotations
import contextlib, hashlib, json, math, os, sys, time, urllib.request, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tcdt  # noqa: E402

# ----------------------------------------------------------------------------
# 0. Design, fixed in advance
# ----------------------------------------------------------------------------
URL = "https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip"
SHA256 = "f2ed1902616c1fe8d2824d872c0b7d2d72be435bf0124d077044fe4be2c6d3e4"   # archive used for the paper
OUT = Path(os.environ.get("OULAD_OUT", "."))
DATA = Path(os.environ.get("OULAD_DATA", "oulad_data"))
N_JOBS = int(os.environ.get("OULAD_JOBS", "5"))

TIMES = (30, 60, 120, 180)                       # decision times, days from module start
K = len(TIMES)
TRAIN_PRES, TEST_PRES = ("2013B", "2013J", "2014B"), ("2014J",)
PAR = dict(alpha=0.05, minsplit=200, minbucket=100, maxdepth=2, tau=0.5)       # not tuned
TAUS, DEPTHS = (0.3, 0.4, 0.5, 0.6, 0.7), (1, 2, 3)
ALL_MODELS = ("tcdt", "landmark", "filtered", "retro", "stage1", "logit", "forest", "majority")
TREE_MODELS = ("tcdt", "landmark", "filtered", "retro", "stage1")
N_BOOT, BOOT_SEED = 1000, 20261121
CV_FOLDS, CV_REPEATS, CV_SEED = 5, int(os.environ.get("OULAD_CV_REPEATS", "5")), 1
LEAK_N, LEAK_SEED = 200, 7
KEY = ["code_module", "code_presentation", "id_student"]
CI_METRICS = ("accuracy", "sensitivity", "specificity", "precision", "f1", "balanced_accuracy",
              "timely_sensitivity", "ahead_sensitivity")

FEATURES = {   # column name -> readable name
    "clicks_total": "VLE clicks to date",
    "clicks_30d": "VLE clicks in the last 30 days",
    "active_days": "active days to date",
    "active_days_30d": "active days in the last 30 days",
    "clicks_pre": "VLE clicks before day 0",
    "assess_due": "assessments due",
    "assess_submitted": "due assessments submitted",
    "share_submitted": "share of due assessments submitted",
    "mean_score": "mean score of submitted assessments",
    "late_submissions": "late submissions",
}
SHORT = {"clicks_total": "clicks", "clicks_30d": "clicks (30 d)", "active_days": "active days",
         "active_days_30d": "active days (30 d)", "clicks_pre": "pre-start clicks", "assess_due": "assessments due",
         "assess_submitted": "submitted", "share_submitted": "share submitted", "mean_score": "mean score",
         "late_submissions": "late submissions"}
LOG_FEATURES = ("clicks_total", "clicks_30d", "clicks_pre")      # stored as log1p(count)
COUNT_FEATURES = ("active_days", "active_days_30d", "assess_due", "assess_submitted", "late_submissions")
DEMOGRAPHICS = {
    "num_of_prev_attempts": "previous attempts",
    "studied_credits": "studied credits",
    "highest_education": "highest education (0-4)",
    "imd_band": "deprivation band (0-9)",
}
EDU_ORDER = ["No Formal quals", "Lower Than A Level", "A Level or Equivalent", "HE Qualification",
             "Post Graduate Qualification"]
MODEL_LABELS = {"tcdt": "TCDT", "landmark": "Landmark tree cascade", "filtered": "Filtered tree cascade", "logit": "Logistic regression cascade",
                "forest": "Random forest cascade", "stage1": "Stage-1 tree (day 30 only)",
                "retro": "Retrospective tree", "majority": "Majority rule"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------
def download() -> tuple[Path, str]:
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / "oulad.zip"
    if not path.exists():
        log(f"downloading {URL}")
        urllib.request.urlretrieve(URL, path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != SHA256:
        log(f"WARNING: archive checksum {sha} differs from the one used for the paper ({SHA256})")
    return path, sha


def load(path: Path) -> dict:
    """Raw tables.  The UCI files code missing values as '?'."""
    z = zipfile.ZipFile(path)
    rd = lambda name, **kw: pd.read_csv(z.open(name), na_values="?", **kw)
    raw = {"info": rd("studentInfo.csv"), "reg": rd("studentRegistration.csv"),
           "ass": rd("assessments.csv"), "sa": rd("studentAssessment.csv"), "courses": rd("courses.csv"),
           "vle": rd("studentVle.csv", dtype={"code_module": "category", "code_presentation": "category",
                                              "id_student": "int32", "id_site": "int32", "date": "int16",
                                              "sum_click": "int32"})}
    return raw


def registrations(raw: dict) -> pd.DataFrame:
    """One row per student-module-presentation registration; 'rid' is the object id."""
    r = raw["info"].merge(raw["reg"], on=KEY, how="left", validate="one_to_one")
    r["rid"] = r["code_module"] + "_" + r["code_presentation"] + "_" + r["id_student"].astype(str)
    assert r["rid"].is_unique
    return r


# ----------------------------------------------------------------------------
# 2. Features known at t, computed from records dated <= t only
# ----------------------------------------------------------------------------
def prepare_logs(regs: pd.DataFrame, vle: pd.DataFrame, sa: pd.DataFrame, ass: pd.DataFrame):
    """Attach the registration to every log record.
    Returns (daily clicks per registration and day, submissions with their deadline, deadlines)."""
    k = regs[KEY + ["rid"]].copy()
    for c in KEY[:2]:                                   # same categories as the click log
        k[c] = pd.Categorical(k[c], categories=vle[c].cat.categories)
    k["id_student"] = k["id_student"].astype("int32")
    k["ri"] = np.arange(len(k))
    v = vle.merge(k[KEY + ["ri"]], on=KEY, how="inner")
    daily = v.groupby(["ri", "date"], sort=False)["sum_click"].sum().reset_index()
    daily["rid"] = k["rid"].to_numpy()[daily["ri"].to_numpy()]
    due = ass.dropna(subset=["date"])[["id_assessment", "code_module", "code_presentation", "date"]]
    due = due.rename(columns={"date": "deadline"})      # exams without a date are held at the module end
    subm = sa.merge(due, on="id_assessment", how="inner").merge(regs[KEY + ["rid"]], on=KEY, how="inner")
    return daily[["rid", "date", "sum_click"]], subm[["rid", "deadline", "date_submitted", "score"]], due


def features_at(logs, regs: pd.DataFrame, t: int) -> pd.DataFrame:
    """Feature table at decision time t for every registration in `regs`.
    Every filter below is of the form `date <= t`; nothing dated later is read."""
    daily, subm, due = logs
    ids = pd.Index(regs["rid"], name="id")
    agg = lambda frame, col, how: frame.groupby("rid")[col].agg(how).reindex(ids).fillna(0.0).astype(float)
    d = daily[daily["date"] <= t]
    recent = d[d["date"] > t - 30]                      # the 30 days (t-30, t]
    F = pd.DataFrame(index=ids)
    F["clicks_total"] = np.log1p(agg(d, "sum_click", "sum"))
    F["clicks_30d"] = np.log1p(agg(recent, "sum_click", "sum"))
    F["active_days"] = agg(d, "date", "count")          # `daily` holds one row per registration and day
    F["active_days_30d"] = agg(recent, "date", "count")
    F["clicks_pre"] = np.log1p(agg(d[d["date"] < 0], "sum_click", "sum"))
    n_due = due[due["deadline"] <= t].groupby(["code_module", "code_presentation"]).size()
    mp = pd.MultiIndex.from_frame(regs[["code_module", "code_presentation"]])
    F["assess_due"] = n_due.reindex(mp).fillna(0.0).to_numpy(float)
    s = subm[(subm["deadline"] <= t) & (subm["date_submitted"] <= t)]
    F["assess_submitted"] = agg(s, "deadline", "count")
    F["share_submitted"] = np.where(F["assess_due"] > 0, F["assess_submitted"] / F["assess_due"].replace(0, 1), 0.0)
    F["mean_score"] = s.groupby("rid")["score"].mean().reindex(ids).fillna(0.0).astype(float)   # NaN scores skipped
    F["late_submissions"] = agg(s[s["date_submitted"] > s["deadline"]], "deadline", "count")
    assert list(F.columns) == list(FEATURES) and not F.isna().any().any()
    return F


def at_risk(regs: pd.DataFrame, t: int) -> pd.Index:
    u = regs["date_unregistration"]
    return pd.Index(regs.loc[u.isna() | (u > t), "rid"], name="id")


def stage_tables(F_all, regs):
    """X[k-1]: rows = registrations at risk at t_k."""
    return [F_all[k].loc[at_risk(regs, t)] for k, t in enumerate(TIMES)]


def wide_table(F_all, ids) -> pd.DataFrame:
    """Retrospective table: every feature at every decision time, computed from
    the raw logs for ALL registrations, also for those that have already left
    (their logs simply show no further activity)."""
    return pd.concat([F_all[k].loc[ids].add_suffix(f"@t{k + 1}") for k in range(K)], axis=1)


def hazard_targets(regs, X):
    """y_k = 1 if the registration is withdrawn in (t_k, t_k+1]; after t_K for the last stage."""
    u = regs.set_index("rid")["date_unregistration"]
    out = []
    for k, t in enumerate(TIMES):
        hi = TIMES[k + 1] if k + 1 < K else np.inf
        uk = u.loc[X[k].index]
        out.append(((uk > t) & (uk <= hi)).astype(int))
    return out


def demographic_table(regs, train_ids) -> pd.DataFrame:
    D = pd.DataFrame(index=pd.Index(regs["rid"], name="id"))
    D["num_of_prev_attempts"] = regs["num_of_prev_attempts"].to_numpy(float)
    D["studied_credits"] = regs["studied_credits"].to_numpy(float)
    D["highest_education"] = regs["highest_education"].map({v: i for i, v in enumerate(EDU_ORDER)}).to_numpy(float)
    D["imd_band"] = (regs["imd_band"].str.extract(r"^(\d+)-")[0].astype(float) / 10).to_numpy()   # '10-20' -> 1
    med = D.loc[D.index.intersection(train_ids), "imd_band"].median()
    D["imd_band"] = D["imd_band"].fillna(med)           # missing band -> training median
    assert not D.isna().any().any()
    return D


# ----------------------------------------------------------------------------
# 3. Policies (tcdt.run_policies with the raw-log retrospective table)
# ----------------------------------------------------------------------------
@contextlib.contextmanager
def raw_log_retro(wide):
    """tcdt.run_policies builds the retrospective table by carrying the last
    stage-table value forward.  The design asks for the table computed from the
    raw logs instead, so the builder is replaced for the duration of the call;
    the module file and the tree algorithm are untouched."""
    original = tcdt.retrospective_table
    if wide is not None:
        tcdt.retrospective_table = lambda X, fill_new=1.0: wide.loc[X[0].index]
    try:
        yield
    finally:
        tcdt.retrospective_table = original


def policies(X, y, train_ids, test_ids, par, models, wide, seed=0, return_predictions=False):
    with raw_log_retro(wide):
        return tcdt.run_policies(X, y, train_ids, test_ids, par, models=models, seed=seed,
                                 return_predictions=return_predictions)


def _sens_job(label, X, y, train_ids, test_ids, par_kw, models, wide):
    res = policies(X, y, train_ids, test_ids, tcdt.Params(**par_kw), models, wide)
    for c, v in reversed(list(label.items())):
        res.insert(0, c, v)
    return res


def _cv_job(r, X, y, par_kw, wide):
    with raw_log_retro(wide):                           # repeat r of tcdt.repeated_cv(seed=CV_SEED)
        res = tcdt.repeated_cv(X, y, tcdt.Params(**par_kw), folds=CV_FOLDS, repeats=1, seed=CV_SEED + r)
    res["repeat"] = r
    return res


def parallel(jobs):
    from joblib import Parallel, delayed
    return Parallel(n_jobs=N_JOBS)(delayed(f)(*a) for f, a in jobs)


def event_fate(y, pred, stage, last) -> dict:
    y, pred, lead = np.asarray(y), np.asarray(pred), np.asarray(last) - np.asarray(stage)
    hit = (y == 1) & (pred == 1)
    return {"events": int((y == 1).sum()), "events_flagged_while_registered": int((hit & (lead >= 0)).sum()),
            "events_flagged_after_leaving": int((hit & (lead < 0)).sum()),
            "events_not_flagged": int(((y == 1) & (pred == 0)).sum())}


def bootstrap(y, last, preds, n_boot=N_BOOT, seed=BOOT_SEED) -> dict:
    """Percentile bootstrap over test registrations; the same resamples for all policies.
    Returns {model: {metric: array(n_boot)}}."""
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.integers(0, n, size=(n_boot, n))
    y = np.asarray(y).astype(bool)
    out = {}
    for name, p in preds.items():
        pr = p["pred"].to_numpy().astype(bool)
        lead = np.asarray(last) - p["stage"].to_numpy()
        cnt = lambda a: a[idx].sum(axis=1).astype(float)
        tp, fp, fn, tn = cnt(y & pr), cnt(~y & pr), cnt(y & ~pr), cnt(~y & ~pr)
        timely, ahead = cnt(y & pr & (lead >= 0)), cnt(y & pr & (lead >= 1))
        with np.errstate(divide="ignore", invalid="ignore"):
            sens, spec = tp / (tp + fn), tn / (tn + fp)
            out[name] = {"accuracy": (tp + tn) / n, "sensitivity": sens, "specificity": spec,
                         "precision": tp / (tp + fp), "f1": 2 * tp / (2 * tp + fp + fn),
                         "balanced_accuracy": (sens + spec) / 2,
                         "timely_sensitivity": timely / (tp + fn), "ahead_sensitivity": ahead / (tp + fn)}
    return out


def pct(a):
    a = a[~np.isnan(a)]
    return (float("nan"), float("nan")) if len(a) == 0 else tuple(np.percentile(a, [2.5, 97.5]))


# ----------------------------------------------------------------------------
# 4. Readable rules
# ----------------------------------------------------------------------------
def _cut(f, thr):
    """Threshold as it reads on the original scale (click counts are stored as log1p)."""
    if f in LOG_FEATURES:
        return str(math.floor(math.expm1(thr) + 1e-9))
    if f in COUNT_FEATURES or f in DEMOGRAPHICS:
        return str(math.floor(thr + 1e-9))
    return f"{thr:.3g}"


def rule_text(f, thr, left, names=None):
    names = names or {**FEATURES, **DEMOGRAPHICS}
    return f"{names.get(f, f)} {'<=' if left else '>'} {_cut(f, thr)}"


def leaves_with_rules(node, conds=(), names=None):
    """Within-stage leaves with the conjunction of conditions that leads to each;
    repeated conditions on one variable are merged into a single interval."""
    names = names or {**FEATURES, **DEMOGRAPHICS}
    if node.kind == "leaf":
        lo, hi, order = {}, {}, []
        for f, thr, left in conds:
            if f not in order:
                order.append(f)
            if left:
                hi[f] = min(hi.get(f, np.inf), thr)
            else:
                lo[f] = max(lo.get(f, -np.inf), thr)
        parts = []
        for f in order:
            if f in lo and f in hi:
                parts.append(f"{_cut(f, lo[f])} < {names.get(f, f)} <= {_cut(f, hi[f])}")
            elif f in hi:
                parts.append(f"{names.get(f, f)} <= {_cut(f, hi[f])}")
            else:
                parts.append(f"{names.get(f, f)} > {_cut(f, lo[f])}")
        return [(node, " and ".join(parts) if parts else "all")]
    return (leaves_with_rules(node.left, conds + ((node.feature, node.threshold, True),), names)
            + leaves_with_rules(node.right, conds + ((node.feature, node.threshold, False),), names))


# ----------------------------------------------------------------------------
# 5. Hazard mode
# ----------------------------------------------------------------------------
def hazard_walk(tree, X, yh):
    """Send a set of objects through the hazard tree stage by stage.
    Returns (leaf table, Series object id -> tuple of leaf ids visited)."""
    rows, path_of = [], {}

    def rec(root, k, ids, rules, lids):
        Xk = X[k - 1].loc[ids]
        members = tcdt.assign(root, Xk)
        for leaf, rule in leaves_with_rules(root):
            m = Xk.index[members[leaf.id]]
            yk = yh[k - 1].loc[m]
            r2, l2 = rules + (f"day {TIMES[k - 1]}: {rule}",), lids + (leaf.id,)
            rows.append({"stage": k, "leaf": leaf.id, "path": ">".join(map(str, l2)), "rule": "; ".join(r2),
                         "n": len(m), "events": int(yk.sum()), "hazard_fitted": leaf.risk})
            for i in m:
                path_of[i] = l2
            if k < len(X) and leaf.cont is not None:
                nxt = m.intersection(X[k].index)
                if len(nxt):
                    rec(leaf.cont, k + 1, nxt, r2, l2)
    rec(tree.root, 1, X[0].index, (), ())
    return pd.DataFrame(rows), pd.Series(path_of)


def life_table(X, yh):
    n = np.array([len(x) for x in X], float)
    d = np.array([int(y.sum()) for y in yh], float)
    return n, d, np.cumprod(1 - d / n)


# ----------------------------------------------------------------------------
# 6. Figures
# ----------------------------------------------------------------------------
def figure_style():
    """Same settings as the figure-style helper apply_figure_style(sizes=(8, 7, 6))."""
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "lines.linewidth": 1.2, "patch.linewidth": 0.6, "legend.frameon": False,
        "figure.dpi": 200, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


def panel_letter(ax, letter, dx=-0.02, dy=1.06):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right")


def fig_timing(hold: pd.DataFrame, path: Path):
    """Where each policy flags the true events of the hold-out, next to its accuracy."""
    import matplotlib.pyplot as plt
    order = [m for m in ("tcdt", "landmark", "logit", "forest", "stage1", "retro", "majority") if m in hold.index]
    h = hold.loc[order]
    ev = h["events"].to_numpy(float)
    blues = ["#08306b", "#2171b5", "#6baed6", "#c6dbef"]            # earlier alarm = darker
    late_col, miss_col = "#d95f02", "#e6e6e6"
    # an alarm of the retrospective tree is dated t_K; split it by whether the student is still registered
    seg = []
    for k in range(1, K + 1):
        v = h[f"events_flagged_t{k}"].to_numpy(float)
        if k == K:
            v = v - h["events_flagged_after_leaving"].to_numpy(float)
        seg.append((f"flagged at day {TIMES[k - 1]}", v / ev, blues[k - 1]))
    seg.append(("flagged after the student had left", h["events_flagged_after_leaving"].to_numpy(float) / ev, late_col))
    seg.append(("never flagged", h["events_not_flagged"].to_numpy(float) / ev, miss_col))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [2.6, 1], "wspace": 0.06})
    ypos = np.arange(len(order))[::-1]
    left = np.zeros(len(order))
    for name, v, col in seg:
        a.barh(ypos, v, left=left, color=col, edgecolor="white", linewidth=0.4, height=0.72, label=name)
        left += v
    a.set_yticks(ypos, [MODEL_LABELS[m] for m in order], fontsize=7)
    a.set_xlim(0, 1); a.set_ylim(-0.6, len(order) - 0.4)
    a.set_xlabel("Share of true events in the hold-out (Withdrawn or Fail)")
    a.set_title("When each policy flags the true events", pad=30)
    a.legend(ncol=3, loc="lower left", bbox_to_anchor=(-0.02, 1.0), handlelength=1.0, columnspacing=1.0,
             borderaxespad=0.2)
    a.tick_params(axis="y", length=0)
    b.errorbar(h["accuracy"], ypos, xerr=[h["accuracy"] - h["accuracy_lo"], h["accuracy_hi"] - h["accuracy"]],
               fmt="o", ms=3.5, color="black", elinewidth=0.9, capsize=0)
    for yy, v in zip(ypos, h["accuracy"]):
        b.annotate(f"{v:.3f}", (v, yy), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=6)
    lo, hi = h["accuracy_lo"].min(), h["accuracy_hi"].max()
    b.set_xlim(lo - 0.04 * (hi - lo) - 0.01, hi + 0.04 * (hi - lo) + 0.01)
    b.set_ylim(a.get_ylim()); b.set_yticks(ypos, []); b.tick_params(axis="y", length=0)
    b.set_xlabel("Accuracy (95% interval)")
    b.set_title("Hold-out accuracy", pad=30)
    panel_letter(a, "a", dx=-0.30, dy=1.22); panel_letter(b, "b", dx=-0.04, dy=1.22)
    fig.savefig(path)
    return fig


def fig_hazard(leaf: pd.DataFrame, paths: pd.DataFrame, stage: pd.DataFrame, root_rules: dict, path: Path):
    """Path-specific survival curves of the hazard tree against the hold-out life table, and leaf calibration.
    root_rules: {stage-1 leaf id (str): short rule text}."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    end = 262                                            # median module length; the last interval ends there
    xs = list(TIMES) + [end]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.5, 1]}, layout="constrained")
    roots = leaf[leaf["stage"] == 1].sort_values("hazard_fitted")
    ramp = ["#1b7837", "#7fbf7b", "#c2a5cf", "#762a83"]             # low to high day-30 hazard
    pick = np.round(np.linspace(0, len(ramp) - 1, len(roots))).astype(int) if len(roots) > 1 else [0]
    cols = {str(l): ramp[i] for l, i in zip(roots["leaf"], pick)}
    for _, p in paths.iterrows():
        sv = [1.0] + [p[f"survival_after_stage{k}"] for k in range(1, K + 1)]
        a.plot(xs, sv, color=cols[p["path"].split(">")[0]], lw=0.7, alpha=0.8, zorder=2)
    a.plot(xs, [1.0] + list(stage["survival_test_life_table"]), color="black", lw=2.0, marker="o", ms=3.5, zorder=4)
    a.plot(xs, [1.0] + list(stage["survival_test_predicted"]), ls="none", marker="s", ms=6.5, mfc="none", mec="black",
           mew=0.8, zorder=5)
    a.set_xticks(xs, [str(t) for t in TIMES] + ["end"])
    a.set_xlabel("Days from module start"); a.set_ylabel("Share still registered")
    a.set_ylim(0, 1.03); a.set_xlim(TIMES[0] - 6, end + 6)
    a.set_title("Survival from day 30 along each root-to-leaf path")
    hd = [Line2D([], [], color="black", lw=2.0, marker="o", ms=3.5, label="hold-out life table (Kaplan-Meier)"),
          Line2D([], [], ls="none", marker="s", ms=5.5, mfc="none", mec="black", mew=0.8,
                 label="hazard tree, mean prediction on the hold-out")]
    for _, r in roots.iterrows():
        hd.append(Line2D([], [], color=cols[str(r["leaf"])], lw=1.2, label="day 30: " + root_rules[str(r["leaf"])]))
    a.legend(handles=hd, loc="lower left", fontsize=6, handlelength=1.6, labelspacing=0.3)
    scol = ["#08306b", "#2171b5", "#6baed6", "#f16913"]
    lim = 0.0
    for k in range(1, K + 1):
        d = leaf[(leaf["stage"] == k) & (leaf["n_test"] > 0)]
        b.scatter(d["hazard_fitted"], d["hazard_test_observed"], s=4 + 60 * d["n_test"] / leaf["n_test"].max(),
                  color=scol[k - 1], alpha=0.8, edgecolor="white", linewidth=0.3, zorder=3,
                  label=f"{TIMES[k - 1]}-{TIMES[k]}" if k < K else f"{TIMES[-1]} to end")
        if len(d):
            lim = max(lim, d["hazard_fitted"].max(), d["hazard_test_observed"].max())
    lim = lim * 1.08
    b.plot([0, lim], [0, lim], color="#888888", lw=0.8, zorder=1)
    b.set_xlim(-0.03 * lim, lim); b.set_ylim(-0.03 * lim, lim); b.set_box_aspect(1)
    b.set_xlabel("Leaf hazard fitted on 2013B-2014B"); b.set_ylabel("Withdrawal share observed in 2014J")
    b.set_title("Fitted leaf hazards against the hold-out")
    b.legend(title="withdrawal in days", title_fontsize=6, fontsize=6, loc="upper left", handletextpad=0.2,
             alignment="left")
    panel_letter(a, "a", dx=-0.09); panel_letter(b, "b", dx=-0.14)
    fig.savefig(path)
    return fig


# ----------------------------------------------------------------------------
# 7. Main
# ----------------------------------------------------------------------------
def main():
    T0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    timing = {}
    par = tcdt.Params(**PAR)

    # ---- data ---------------------------------------------------------------
    t0 = time.perf_counter()
    zpath, sha = download()
    raw = load(zpath)
    regs_all = registrations(raw)
    assert len(regs_all) == 32593 and len(raw["vle"]) == 10655280, "not the full OULAD"
    u = regs_all["date_unregistration"]
    excluded = u <= 0
    regs = regs_all[~excluded].reset_index(drop=True)
    log(f"registrations {len(regs_all)}, excluded (unregistered on or before day 0) {int(excluded.sum())}, "
        f"kept {len(regs)}; click-log rows {len(raw['vle'])}")
    logs = prepare_logs(regs, raw["vle"], raw["sa"], raw["ass"])
    F_all = [features_at(logs, regs, t) for t in TIMES]              # all kept registrations, every time
    X = stage_tables(F_all, regs)
    ids1 = X[0].index
    W = wide_table(F_all, ids1)
    meta = regs.set_index("rid")
    y = meta["final_result"].isin(["Withdrawn", "Fail"]).astype(int)
    y_wd = (meta["final_result"] == "Withdrawn").astype(int)
    train_ids = ids1[meta.loc[ids1, "code_presentation"].isin(TRAIN_PRES)]
    test_ids = ids1[meta.loc[ids1, "code_presentation"].isin(TEST_PRES)]
    assert len(train_ids) + len(test_ids) == len(ids1)
    yh = hazard_targets(regs, X)
    last = tcdt.last_stage_of(X)
    timing["data and features"] = time.perf_counter() - t0
    log(f"risk sets {[len(x) for x in X]}; train {len(train_ids)}, test {len(test_ids)}")

    # ---- population table ---------------------------------------------------
    pop = regs_all.assign(excluded=excluded, pre_t1=(u > 0) & (u <= TIMES[0]),
                          split=np.where(regs_all["code_presentation"].isin(TRAIN_PRES), "train", "test"))
    for k, t in enumerate(TIMES, start=1):
        pop[f"at_risk_t{k}"] = ~pop["excluded"] & (u.isna() | (u > t))
        hi = TIMES[k] if k < K else np.inf
        pop[f"withdrawn_after_t{k}"] = pop[f"at_risk_t{k}"] & (u > t) & (u <= hi)
    in1 = pop["at_risk_t1"]
    pop["event_wf"] = in1 & pop["final_result"].isin(["Withdrawn", "Fail"])
    pop["event_w"] = in1 & (pop["final_result"] == "Withdrawn")
    pop["withdrawn_no_date"] = in1 & (pop["final_result"] == "Withdrawn") & u.isna()

    def pop_row(d, **lab):
        r = {**lab, "registrations": len(d), "excluded_unregistered_by_day0": int(d["excluded"].sum()),
             "withdrawn_day1_to_30_never_at_risk": int(d["pre_t1"].sum())}
        for k in range(1, K + 1):
            r[f"at_risk_t{k}"] = int(d[f"at_risk_t{k}"].sum())
        n1 = max(r["at_risk_t1"], 1)
        r.update(events_withdrawn_or_fail=int(d["event_wf"].sum()), event_rate_withdrawn_or_fail=d["event_wf"].sum() / n1,
                 events_withdrawn=int(d["event_w"].sum()), event_rate_withdrawn=d["event_w"].sum() / n1,
                 withdrawn_without_date=int(d["withdrawn_no_date"].sum()))
        for k in range(1, K + 1):
            r[f"withdrawn_after_t{k}"] = int(d[f"withdrawn_after_t{k}"].sum())
            r[f"hazard_t{k}"] = d[f"withdrawn_after_t{k}"].sum() / max(r[f"at_risk_t{k}"], 1)
        return r
    rows = [pop_row(d, split=d["split"].iloc[0], code_module=m, code_presentation=p)
            for (m, p), d in pop.groupby(["code_module", "code_presentation"])]
    rows += [pop_row(pop[pop["split"] == s], split=s, code_module="ALL", code_presentation="+".join(pp))
             for s, pp in (("train", TRAIN_PRES), ("test", TEST_PRES))]
    rows.append(pop_row(pop, split="all", code_module="ALL", code_presentation="ALL"))
    population = pd.DataFrame(rows)
    # the same student can hold several registrations, also across the train/test boundary
    stu_tr = set(meta.loc[train_ids, "id_student"])
    overlap = {"students_with_several_registrations": int((regs_all.groupby("id_student").size() > 1).sum()),
               "test_registrations_of_students_also_in_training": int(meta.loc[test_ids, "id_student"].isin(stu_tr).sum())}
    population.to_csv(OUT / "oulad_population.csv", index=False)

    # ---- hold-out -----------------------------------------------------------
    t0 = time.perf_counter()
    res, preds = policies(X, y, train_ids, test_ids, par, ALL_MODELS, W, return_predictions=True)
    # for the record: the module's own retrospective table (last stage value carried forward)
    res_c, preds_c = tcdt.run_policies(X, y, train_ids, test_ids, par, models=("retro",), return_predictions=True)
    res = pd.concat([res, res_c.assign(model="retro_carry_forward")], ignore_index=True)
    preds["retro_carry_forward"] = preds_c["retro"]
    yte, last_te = y.loc[test_ids], last.loc[test_ids]
    for p in preds.values():
        assert p.index.equals(yte.index)
    boot = bootstrap(yte.to_numpy(), last_te.to_numpy(), preds)
    hold = res.set_index("model")
    n_pre = int(pop.loc[(pop["split"] == "test"), "pre_t1"].sum())    # withdrawn in days 1-30: no policy can see them
    for name, p in preds.items():
        for mname in CI_METRICS:
            hold.loc[name, mname + "_lo"], hold.loc[name, mname + "_hi"] = pct(boot[name][mname])
        fate = event_fate(yte, p["pred"], p["stage"], last_te)
        for c, v in fate.items():
            hold.loc[name, c] = v
        hold.loc[name, "timely_sensitivity_incl_withdrawn_before_t1"] = (
            fate["events_flagged_while_registered"] / (fate["events"] + n_pre))
    hold["n_test"] = len(yte)
    for other in ("landmark", "filtered", "retro", "logit", "forest", "stage1"):   # paired differences, same resamples
        name = f"tcdt_minus_{other}"
        for mname in CI_METRICS:
            hold.loc[name, mname] = hold.loc["tcdt", mname] - hold.loc[other, mname]
            hold.loc[name, mname + "_lo"], hold.loc[name, mname + "_hi"] = pct(boot["tcdt"][mname] - boot[other][mname])
    front = [c for mname in CI_METRICS for c in (mname, mname + "_lo", mname + "_hi")]
    hold = hold[front + [c for c in hold.columns if c not in front]]
    hold.to_csv(OUT / "oulad_holdout_metrics.csv")
    timing["hold-out policies and bootstrap"] = time.perf_counter() - t0
    log("hold-out done\n" + hold[["accuracy", "sensitivity", "specificity", "timely_sensitivity",
                                  "ahead_sensitivity", "splits", "tci"]].round(3).to_string())

    # ---- the fitted tree ----------------------------------------------------
    Xtr, Xte = tcdt.subset(X, train_ids), tcdt.subset(X, test_ids)
    tree = tcdt.TCDT(par).fit(Xtr, y.loc[train_ids])
    assert tree.predict(Xte)["pred"].equals(preds["tcdt"]["pred"])
    head = (f"# TCDT, warning mode, OULAD; target: final result Withdrawn or Fail\n"
            f"# fitted on presentations {', '.join(TRAIN_PRES)} (n = {len(train_ids)} registrations at risk at day {TIMES[0]})\n"
            f"# decision times t1..t4 = days {', '.join(map(str, TIMES))}; {PAR}\n"
            f"# n = training registrations in the node, risk = share with the event, p = adjusted p-value of the split\n"
            f"# summary: {tree.summary()}\n")
    (OUT / "oulad_tree.txt").write_text(head + tree.to_text(fmt=rule_text) + "\n")
    (OUT / "oulad_tree.json").write_text(json.dumps(tcdt.tree_to_dict(tree.root), indent=1))

    # ---- cross-validation on the training presentations --------------------
    t0 = time.perf_counter()
    cv = pd.concat(parallel([(_cv_job, (r, Xtr, y.loc[train_ids], PAR, W)) for r in range(CV_REPEATS)]),
                   ignore_index=True)
    num = [c for c in cv.columns if c not in ("repeat", "model")]
    summ = [cv.groupby("model", sort=False)[num].mean().reset_index().assign(repeat="mean"),
            cv.groupby("model", sort=False)[num].std(ddof=1).reset_index().assign(repeat="sd")]
    cv_out = pd.concat([cv.astype({"repeat": object})] + summ, ignore_index=True)[["repeat", "model"] + num]
    cv_out.to_csv(OUT / "oulad_cv_metrics.csv", index=False)
    timing[f"{CV_FOLDS}x{CV_REPEATS} cross-validation"] = time.perf_counter() - t0
    log("cross-validation done")

    # ---- sensitivity --------------------------------------------------------
    t0 = time.perf_counter()
    D = demographic_table(regs, train_ids)
    Xd = [x.join(D) for x in X]
    Wd = W.join(D.add_suffix("@t1"))
    jobs = []
    for tau in TAUS:
        for depth in DEPTHS:
            pk = {**PAR, "tau": tau, "maxdepth": depth}
            models = ALL_MODELS if depth == PAR["maxdepth"] else TREE_MODELS   # logit/forest/majority ignore depth
            lab = {"analysis": "tau_maxdepth", "target": "withdrawn_or_fail", "features": "behaviour",
                   "tau": tau, "maxdepth": depth}
            jobs.append((_sens_job, (lab, X, y, train_ids, test_ids, pk, models, W)))
    jobs.append((_sens_job, ({"analysis": "target_withdrawn_only", "target": "withdrawn", "features": "behaviour",
                              "tau": PAR["tau"], "maxdepth": PAR["maxdepth"]},
                             X, y_wd, train_ids, test_ids, PAR, ALL_MODELS, W)))
    jobs.append((_sens_job, ({"analysis": "with_demographics", "target": "withdrawn_or_fail",
                              "features": "behaviour+demographics", "tau": PAR["tau"], "maxdepth": PAR["maxdepth"]},
                             Xd, y, train_ids, test_ids, PAR, ALL_MODELS, Wd)))
    sens = pd.concat(parallel(jobs), ignore_index=True)
    sens.to_csv(OUT / "oulad_sensitivity.csv", index=False)
    chk = sens[(sens["analysis"] == "tau_maxdepth") & (sens["tau"] == PAR["tau"]) & (sens["maxdepth"] == PAR["maxdepth"])]
    assert np.allclose(chk.set_index("model")["accuracy"], hold.loc[chk["model"], "accuracy"])
    timing["sensitivity analyses"] = time.perf_counter() - t0
    log("sensitivity done")

    # ---- hazard mode --------------------------------------------------------
    t0 = time.perf_counter()
    yh_tr = [s.loc[x.index] for s, x in zip(yh, Xtr)]
    yh_te = [s.loc[x.index] for s, x in zip(yh, Xte)]
    htree = tcdt.TCDT(par, mode="hazard").fit(Xtr, yh_tr)
    leaf_tr, _ = hazard_walk(htree, Xtr, yh_tr)
    leaf_te, path_te = hazard_walk(htree, Xte, yh_te)
    assert np.allclose(leaf_tr["events"] / leaf_tr["n"], leaf_tr["hazard_fitted"])      # walk reproduces the fit
    leaf = leaf_tr.rename(columns={"n": "n_train", "events": "events_train"}).merge(
        leaf_te[["path", "n", "events"]].rename(columns={"n": "n_test", "events": "events_test"}), on="path", how="left")
    leaf[["n_test", "events_test"]] = leaf[["n_test", "events_test"]].fillna(0).astype(int)
    leaf["hazard_test_observed"] = leaf["events_test"] / leaf["n_test"].replace(0, np.nan)
    H = htree.hazards(Xte)                                           # per-object predictions of the module
    n_tr, d_tr, S_tr = life_table(Xtr, yh_tr)
    n_te, d_te, S_te = life_table(Xte, yh_te)
    stage = pd.DataFrame({"stage": range(1, K + 1), "interval": [f"({TIMES[k]}, {TIMES[k + 1] if k + 1 < K else 'end'}]"
                                                                 for k in range(K)],
                          "n_train": n_tr.astype(int), "events_train": d_tr.astype(int), "hazard_train_life_table": d_tr / n_tr,
                          "n_test": n_te.astype(int), "events_test": d_te.astype(int), "hazard_test_observed": d_te / n_te,
                          "hazard_test_predicted_mean": [H.loc[Xte[k].index, f"h{k + 1}"].mean() for k in range(K)],
                          "n_test_without_prediction": [int(H.loc[Xte[k].index, f"h{k + 1}"].isna().sum()) for k in range(K)],
                          "survival_train_life_table": S_tr, "survival_test_life_table": S_te})
    stage["survival_test_predicted"] = np.cumprod(1 - stage["hazard_test_predicted_mean"])
    lt = leaf[leaf["n_test"] > 0]
    stage["leaf_abs_calibration_error"] = [                           # test-weighted |fitted - observed| over the leaves
        float((d["n_test"] * (d["hazard_fitted"] - d["hazard_test_observed"]).abs()).sum() / d["n_test"].sum())
        for _, d in lt.groupby("stage")]
    stage["leaves"] = leaf.groupby("stage").size().to_numpy()
    # a tree without splits reproduces the life table
    h0 = tcdt.TCDT(tcdt.Params(**{**PAR, "maxdepth": 0}), mode="hazard").fit(Xtr, yh_tr)
    h0_leaf, _ = hazard_walk(h0, Xtr, yh_tr)
    assert np.allclose(np.cumprod(1 - h0_leaf["hazard_fitted"]), S_tr)
    # complete root-to-leaf paths
    hz = leaf.set_index("path")["hazard_fitted"]
    n1 = leaf[leaf["stage"] == 1].set_index("path")["n_test"]
    prow = []
    for pth in leaf.loc[leaf["stage"] == K, "path"]:
        parts = pth.split(">")
        hs = [hz[">".join(parts[:k])] for k in range(1, K + 1)]
        r = {"path": pth, "rule": leaf.set_index("path").loc[pth, "rule"],
             "n_train_last_stage": int(leaf.set_index("path").loc[pth, "n_train"]),
             "n_test_last_stage": int(leaf.set_index("path").loc[pth, "n_test"]),
             "n_test_stage1_leaf": int(n1[parts[0]])}
        for k in range(1, K + 1):
            r[f"hazard_stage{k}"] = hs[k - 1]
            r[f"survival_after_stage{k}"] = float(np.prod([1 - h for h in hs[:k]]))
        prow.append(r)
    paths = pd.DataFrame(prow)
    hazard = pd.concat([leaf.assign(row_type="leaf"), stage.assign(row_type="stage"), paths.assign(row_type="path")],
                       ignore_index=True)
    hazard = hazard[["row_type"] + [c for c in hazard.columns if c != "row_type"]]
    hazard.to_csv(OUT / "oulad_hazard.csv", index=False)
    (OUT / "oulad_hazard_tree.txt").write_text(
        f"# TCDT, hazard mode, OULAD; target of stage k: withdrawal in (t_k, t_k+1], after day {TIMES[-1]} for k = {K}\n"
        f"# fitted on presentations {', '.join(TRAIN_PRES)}; risk = discrete-time hazard of the leaf\n"
        f"# summary: {htree.summary()}\n" + htree.to_text(fmt=rule_text) + "\n")
    timing["hazard mode"] = time.perf_counter() - t0
    log("hazard mode done\n" + stage.round(4).to_string())

    # ---- leakage check ------------------------------------------------------
    t0 = time.perf_counter()
    rng = np.random.default_rng(LEAK_SEED)
    sample = pd.Index(rng.choice(test_ids.to_numpy(), size=LEAK_N, replace=False), name="id")
    cut = TIMES[1]
    regs_s = regs[regs["rid"].isin(sample)].copy()
    regs_s["date_unregistration"] = regs_s["date_unregistration"].where(regs_s["date_unregistration"] <= cut)
    stud = set(regs_s["id_student"])
    vle_s = raw["vle"][raw["vle"]["id_student"].isin(stud) & (raw["vle"]["date"] <= cut)]        # later clicks deleted
    sa_s = raw["sa"][raw["sa"]["id_student"].isin(stud) & (raw["sa"]["date_submitted"] <= cut)]  # later submissions deleted
    ass_s = raw["ass"][raw["ass"]["date"] <= cut]                                                # later deadlines deleted
    logs_s = prepare_logs(regs_s, vle_s, sa_s, ass_s)
    F_s = [features_at(logs_s, regs_s, t) for t in TIMES[:2]]
    X_s = [F_s[k].loc[at_risk(regs_s, TIMES[k])] for k in range(2)]
    same_feat = all(X_s[k].sort_index().equals(X[k].loc[X_s[k].index].sort_index()) for k in range(2))
    same_risk = all(set(X_s[k].index) == set(X[k].index.intersection(sample)) for k in range(2))
    p_full = tree.predict([x.loc[x.index.intersection(sample)] for x in X]).loc[sample]
    p_trunc = tree.predict(X_s).loc[sample]
    early = p_full["stage"] <= 2
    same_pred = bool((p_full.loc[early, ["pred", "stage", "action", "leaf"]]
                      == p_trunc.loc[early, ["pred", "stage", "action", "leaf"]]).all().all())
    later_ok = bool(((p_trunc.loc[~early, "stage"] == 2) & (p_trunc.loc[~early, "action"] == tcdt.DEFER)).all())
    leak = {"sampled_test_registrations": LEAK_N, "records_deleted_after_day": cut,
            "click_rows_deleted": int((raw["vle"]["id_student"].isin(stud) & (raw["vle"]["date"] > cut)).sum()),
            "stage1_stage2_features_identical": bool(same_feat), "risk_sets_identical": bool(same_risk),
            "decided_at_t1_or_t2": int(early.sum()), "identical_predictions_decided_at_t1_or_t2": same_pred,
            "decided_later": int((~early).sum()), "later_objects_deferred_at_t2_in_truncated_run": later_ok,
            "passed": bool(same_feat and same_risk and same_pred and later_ok)}
    pd.Series(leak, name="value").rename_axis("check").to_csv(OUT / "oulad_leakage_check.csv")
    assert leak["passed"], leak
    timing["leakage check"] = time.perf_counter() - t0
    log(f"leakage check: {leak}")

    # ---- figures ------------------------------------------------------------
    figure_style()
    import matplotlib.pyplot as plt
    fig_timing(hold, OUT / "oulad_fig_timing.png"); plt.close("all")
    root_rules = {str(l.id): r.replace(" and ", ", ").replace("<=", "\u2264")
                  for l, r in leaves_with_rules(htree.root, names=SHORT)}
    fig_hazard(leaf, paths, stage, root_rules, OUT / "oulad_fig_hazard.png"); plt.close("all")

    # ---- methods note -------------------------------------------------------
    timing["total"] = time.perf_counter() - T0
    write_methods(sha, population, hold, cv_out, sens, stage, leaf, leak, tree, htree, timing, overlap)
    log(f"finished in {timing['total'] / 60:.1f} min")


def write_methods(sha, population, hold, cv, sens, stage, leaf, leak, tree, htree, timing, overlap):
    import sklearn, scipy, platform
    tot = population[population["code_module"] == "ALL"].set_index("split")
    tr, te, al = tot.loc["train"], tot.loc["test"], tot.loc["all"]
    f = lambda v: f"{float(v):.3f}"
    n = lambda v: f"{int(v):,}"
    same = lambda b: "identical" if b else "DIFFERENT"
    tp = population[(population["split"] == "test") & (population["code_module"] == "ALL")].iloc[0]
    slow = max((k for k in timing if k != "total"), key=timing.get)
    text = f"""# OULAD example: methods note

**Data.** Open University Learning Analytics Dataset (Kuzilek, Hlosta & Zdrahal 2017, CC-BY 4.0), UCI Machine Learning Repository dataset 349, archive `open+university+learning+analytics+dataset.zip` (files dated 2015; SHA-256 `{sha}`), downloaded from archive.ics.uci.edu by the script. The full data are used: {n(al['registrations'])} registrations, 7 modules, 22 module-presentations, 10,655,280 click-log rows. Missing values are coded `?` in this archive.

**Objects and risk sets.** One object is one student-module-presentation registration. {n(al['excluded_unregistered_by_day0'])} registrations unregistered on or before day 0 are excluded. Decision times are days {', '.join(map(str, TIMES))}; a registration is at risk at t_k when its unregistration date is missing or later than t_k. Risk-set sizes: {'; '.join(n(al[f'at_risk_t{k}']) for k in range(1, K + 1))}. A further {n(al['withdrawn_day1_to_30_never_at_risk'])} registrations withdrew in days 1-30 ({n(tp['withdrawn_day1_to_30_never_at_risk'])} of them in the hold-out); no policy can act on them, and they enter only the column `timely_sensitivity_incl_withdrawn_before_t1`.

**Targets.** Warning mode: Withdrawn or Fail (event rate {f(tr['event_rate_withdrawn_or_fail'])} train, {f(te['event_rate_withdrawn_or_fail'])} test, among registrations at risk at day 30). Sensitivity target: Withdrawn only. Hazard mode: unregistration in (t_k, t_k+1], after day 180 for k = 4, defined by the unregistration date.

**Features.** Ten behaviour and assessment variables per decision time, each computed with filters `date <= t_k` only: log1p clicks to date (pre-start clicks included), log1p clicks in (t_k-30, t_k], active days to date and in the last 30 days, log1p clicks before day 0, assessments with deadline <= t_k, how many of those were submitted by t_k, their share, their mean score (missing scores skipped), late submissions. Exams without a date count as not yet due. No demographic variable enters the primary analysis.

**Models and validation.** `tcdt.Params({', '.join(f'{k}={v}' for k, v in PAR.items())})`, not tuned. Train: presentations {', '.join(TRAIN_PRES)} (n = {n(tr['at_risk_t1'])}); test: {TEST_PRES[0]} (n = {n(te['at_risk_t1'])}). All policies of `tcdt.run_policies`; 95% percentile intervals from {N_BOOT} bootstrap resamples of test registrations (same resamples for all policies; paired differences in the rows `tcdt_minus_*`). {CV_FOLDS}-fold stratified cross-validation repeated {CV_REPEATS} times on the training presentations. Sensitivity runs (tau, maxdepth, Withdrawn-only target, added demographics) are scored on the hold-out for information only; nothing was selected on it.

**Deviations and added choices.**
1. The retrospective tree uses a wide table computed from the raw logs for all registrations, as the design requires; `tcdt.run_policies` would instead carry the last stage value forward. The table builder is replaced at call time, the module file is unchanged. The module's own variant is reported as `retro_carry_forward`.
2. Hazard events follow the unregistration date. {n(al['withdrawn_without_date'])} Withdrawn registrations have no date ({n(tp['withdrawn_without_date'])} of them in the hold-out): they stay in every risk set, count as warning-mode events and never as hazard events.
3. Missing `imd_band` (secondary analysis) is set to the training median.
4. The tau x maxdepth grid is run in full; logit, forest and majority do not depend on maxdepth and appear at maxdepth = {PAR['maxdepth']} only.

**Leakage check.** For {leak['sampled_test_registrations']} random test registrations every click, submission and deadline dated after day {leak['records_deleted_after_day']} was deleted ({n(leak['click_rows_deleted'])} click rows) and later unregistration dates were blanked. Recomputed stage-1 and stage-2 features: {same(leak['stage1_stage2_features_identical'])}. TCDT predictions for the {leak['decided_at_t1_or_t2']} registrations decided at t_1 or t_2: {same(leak['identical_predictions_decided_at_t1_or_t2'])}.

**Runtime.** {timing['total'] / 60:.1f} min on {os.cpu_count()} cores with {N_JOBS} worker processes; the longest step is the {slow} ({timing[slow]:.0f} s). Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, scipy {scipy.__version__}, scikit-learn {sklearn.__version__}. Seeds are fixed.

**Limits.**
- Assessment scores carry no marking date; a score of work submitted by t_k may have been released after t_k.
- {n(overlap['students_with_several_registrations'])} students hold more than one registration; {n(overlap['test_registrations_of_students_also_in_training'])} of the {n(te['at_risk_t1'])} test registrations belong to students who also appear in training. The bootstrap resamples registrations and treats them as independent.
- One hold-out presentation; intervals reflect sampling of registrations, not of presentations or modules. The undated withdrawals concentrate in it; if they left after day {TIMES[-1]}, its last-interval hazard is understated.
- A failing student is still registered at every decision time, so an alarm at day 180 counts as timely although little time for intervention remains.
- Decision times, features and parameters were fixed in advance and are not optimised. Module identity is not a feature, but the number of assessments due follows the module calendar and partly stands in for it.
"""
    (OUT / "oulad_methods.md").write_text(text)
    log(f"methods note: {len(text.split())} words")


if __name__ == "__main__":
    main()
