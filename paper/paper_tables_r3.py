"""paper_tables_r3.py -- the tables of the manuscript and Figure 2 (fate of the true events), built from the
result files of synthetic_r3.py, oulad_r3.py, pbc_r3.py and up_r3.py.  Cells are formatted as in the
manuscript (LaTeX minus signs are shown as '-'); paper_numbers_r3.py compares them with the manuscript."""
import os
import numpy as np
import pandas as pd

POLICIES = [("TCDT", "tcdt"), ("Landmark cascade", "landmark"), ("Filtered cascade", "filtered"),
            ("Landmark survival trees", "survtree"), ("Logistic cascade", "logit"), ("Forest cascade", "forest"),
            ("First-stage tree", "stage1"), ("Unconstrained tree, online", "retro_path"),
            ("Time-penalised tree, online", "tpt_path"), ("Unconstrained tree, end of window", "retro"),
            ("Time-penalised tree, end of window", "tpt")]
SINGLE_TREES = ("retro", "retro_path", "tpt", "tpt_path")


def f(v, d=3):
    """Number as printed in the manuscript ('--' for a missing value, '-' for minus)."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    s = f"{v:.{d}f}"
    return "0." + "0" * d if s == "-0." + "0" * d else s


def fs(v, d=3):
    """Signed number (+0.030, -0.003)."""
    if v is None or not np.isfinite(v):
        return "--"
    s = f"{v:+.{d}f}"
    return "+0." + "0" * d if s == "-0." + "0" * d else s


def ci(lo, hi, d=3, sep=" to "):
    return f"{f(lo, d)}{sep}{f(hi, d)}"


def rd(path, name):
    return pd.read_csv(os.path.join(path, name))


# ---------------------------------------------------------------------------------------------------------------
# Table 3: synthetic key-task process
# ---------------------------------------------------------------------------------------------------------------
def synthetic_table(path):
    s = rd(path, "synthetic_r3_key_summary.csv").set_index("model")
    rows = {}
    for lab, m in POLICIES:
        if m not in s.index:
            continue
        r = s.loc[m]
        splits = r["splits_mean"]
        rules = r["rules_mean"] if np.isfinite(r["rules_mean"]) else (splits + 1 if m in SINGLE_TREES else np.nan)
        tests = r["questions_mean"] if m not in ("retro_path", "retro_na_path") else np.nan
        rows[lab] = {"Accuracy": f"{f(r.accuracy_mean)} ({f(r.accuracy_sd)})", "Sens.": f(r.sensitivity_mean),
                     "Spec.": f(r.specificity_mean),
                     "Timely": f"{f(r.timely_sensitivity_mean)} ({f(r.timely_sensitivity_sd)})",
                     "Ahead": f(r.ahead_sensitivity_mean), "Splits": f(splits, 1), "Rules": f(rules, 1),
                     "Tests": f(tests, 1)}
    return pd.DataFrame(rows).T


def synthetic_hp_table(path):
    p = rd(path, "synthetic_r3_paper_table.csv")
    out = pd.DataFrame({"scenario": p.scenario, "cell": p.cell,
                        "acc TCDT": p.acc_tcdt.map(f), "acc filtered": p.acc_filtered.map(f),
                        "d acc": [f"{fs(a)} ({ci(b, c)})" for a, b, c in zip(p.d_acc_filtered, p["d_acc_filtered_p2.5"], p["d_acc_filtered_p97.5"])],
                        "TCDT better": (100 * p.share_tcdt_better_acc).round().astype(int).astype(str) + "%",
                        "d timely": [f"{fs(a)} ({ci(b, c)})" for a, b, c in zip(p.d_timely_filtered, p["d_timely_filtered_p2.5"], p["d_timely_filtered_p97.5"])],
                        "rules TCDT": p.rules_tcdt.round(0).astype(int), "rules filtered (one tree)": p.rules_filtered.round(0).astype(int)})
    return out.set_index(["scenario", "cell"])


def synthetic_extra_values(path):
    """(a) TCDT with two split levels against the filtered cascade with three, process H; (b) weaker later driver."""
    d = rd(path, "synthetic_r3_extra_depth_policies.csv"); H = d[d.scenario == "H"]
    a = H[(H.model == "tcdt") & (H.depth == 2)].set_index("rep").sort_index()
    b = H[(H.model == "filtered") & (H.depth == 3)].set_index("rep").sort_index()
    da, dt = a.accuracy - b.accuracy, a.timely_sensitivity - b.timely_sensitivity
    w = rd(path, "synthetic_r3_extra_weak_policies.csv")
    weak = {}
    for sc in "HP":
        q = w[w.scenario == sc]
        weak[sc] = float((q[q.model == "tcdt"].set_index("rep").accuracy - q[q.model == "filtered"].set_index("rep").accuracy).mean())
    return {"depth_d_acc": float(da.mean()), "depth_d_acc_ci": tuple(np.percentile(da, [2.5, 97.5])),
            "depth_tcdt_better": int((da > 0).sum()), "depth_replicates": len(da), "depth_d_timely": float(dt.mean()),
            "depth_rules_filtered3": float(b.rules.mean()), "depth_rules_tcdt2": float(a.rules.mean()),
            "weak_d_acc_H": weak["H"], "weak_d_acc_P": weak["P"]}


def synthetic_extra_table(path):
    v = synthetic_extra_values(path)
    rows = [("H: TCDT (2 levels) - filtered (3 levels), accuracy",
             f"{fs(v['depth_d_acc'])} ({ci(*v['depth_d_acc_ci'])}); TCDT better in {v['depth_tcdt_better']}/{v['depth_replicates']}"),
            ("H: TCDT (2 levels) - filtered (3 levels), timely sensitivity", fs(v["depth_d_timely"])),
            ("H: rules written as one tree, filtered (3 levels) vs TCDT (2 levels)",
             f"{v['depth_rules_filtered3']:.0f} vs {v['depth_rules_tcdt2']:.0f} ({v['depth_rules_tcdt2']:.1f})"),
            ("weak driver (g = 3): TCDT - filtered accuracy, H", fs(v["weak_d_acc_H"])),
            ("weak driver (g = 3): TCDT - filtered accuracy, P", fs(v["weak_d_acc_P"]))]
    return pd.DataFrame(rows, columns=["quantity", "value"]).set_index("quantity")


# ---------------------------------------------------------------------------------------------------------------
# Student dropout (Table 6)
# ---------------------------------------------------------------------------------------------------------------
UP_GROUPS = [("Rolling training, cohorts 2017--2018", "rolling", "2017-2018", [m for _, m in POLICIES]),
             ("Rolling training, cohort 2019", "rolling", "2019", ["tcdt", "landmark", "filtered"]),
             ("Retrospective split, cohorts 2017--2019", "retrospective", "2017-2019", ["tcdt", "landmark", "filtered"])]


def up_main_table(path, write=True):
    """Point estimates (up_r3_pooled_metrics), 95% bootstrap intervals (up_r3_bootstrap) and alarm counts
    (up_r3_stage_yield) of every policy, design and pool; written to up_r3_main_table.csv."""
    pm = rd(path, "up_r3_pooled_metrics.csv"); bt = rd(path, "up_r3_bootstrap.csv"); sy = rd(path, "up_r3_stage_yield.csv")
    pm = pm[pm.design.isin(["rolling", "retrospective"])]
    rows = []
    for _, r in pm.iterrows():
        out = {"design": r.design, "pool": r.pool, "model": r.model, "n": r.n, "events": r.events}
        for k in ("accuracy", "sensitivity", "timely_sensitivity", "actionable_0", "precision", "alarm_rate"):
            b = bt[(bt.design == r.design) & (bt.pool == r.pool) & (bt.model == r.model) & (bt.metric == k)]
            out[k] = r[k]
            out[k + "_lo"], out[k + "_hi"] = (b.lo.iloc[0], b.hi.iloc[0]) if len(b) else (np.nan, np.nan)
        s = sy[(sy.design == r.design) & (sy.pool == r.pool) & (sy.model == r.model)]
        if len(s):
            s = s.iloc[0]
            out["alarms"] = s.alarms
            out["alarms_t1"] = s.true_alarms_t1 + s.false_alarms_t1
            out["false_alarms"] = sum(s[f"false_alarms_t{k}"] for k in range(1, 5))
        rows.append(out)
    t = pd.DataFrame(rows)
    if write:
        t.to_csv(os.path.join(path, "up_r3_main_table.csv"), index=False)
    return t


def up_table(path):
    fn = os.path.join(path, "up_r3_main_table.csv")
    t = pd.read_csv(fn) if os.path.exists(fn) else up_main_table(path)
    lab = dict((m, l) for l, m in POLICIES)
    rows = {}
    for g, d, pool, models in UP_GROUPS:
        q = t[(t.design == d) & (t.pool == pool)].set_index("model")
        for m in models:
            if m not in q.index:
                continue
            r = q.loc[m]
            rows[(g, lab[m])] = {"Accuracy": f"{f(r.accuracy)} ({ci(r.accuracy_lo, r.accuracy_hi, sep='--')})",
                                 "Sens.": f(r.sensitivity), "Timely": f(r.timely_sensitivity), "Prec.": f(r.precision),
                                 "Alarms": f(r.alarm_rate), "t$_1$/all": f"{int(r.alarms_t1)}/{int(r.alarms)}"}
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------------------------------------------
# OULAD and PBC (Table 5 'public')
# ---------------------------------------------------------------------------------------------------------------
def oulad_holdout(path, variant="full", target="withdrawn_or_fail", split="main", subgroup="all", boot="student_clustered"):
    h = rd(path, "oulad_r3_holdout.csv")
    q = h[(h.analysis.isin(["information", "endpoint", "label_available_split"])) & (h.variant == variant) & (h.target == target)
          & (h.split == split) & (h.subgroup == subgroup) & (h.bootstrap == boot)]
    return q.set_index("model")


def oulad_tpt(path, variant="full"):
    fn = os.path.join(path, "oulad_r3_tpt_holdout.csv")
    if not os.path.exists(fn):
        return pd.DataFrame()
    t = pd.read_csv(fn)
    return t[t.variant == variant].set_index("model")


def oulad_table(path):
    q = oulad_holdout(path)
    t = oulad_tpt(path)
    if len(t):
        q = pd.concat([q, t.loc[[m for m in ("tpt", "tpt_path") if m in t.index]]])
    st = rd(path, "oulad_r3_structure.csv")
    st = st[(st.analysis == "information") & (st.variant == "full") & (st.target == "withdrawn_or_fail") & (st.split == "main")].set_index("model")
    rows = {}
    for lab, m in POLICIES:
        if m not in q.index:
            continue
        r = q.loc[m]
        rules = st.loc[m, "rules"] if m in st.index else np.nan
        rows[lab] = {"Accuracy": f"{f(r.accuracy)} ({ci(r.accuracy_lo, r.accuracy_hi, sep='--')})", "Sens.": f(r.sensitivity),
                     "Timely": f(r.timely_sensitivity), "Act.": f(r.actionable_14), "Prec.": f(r.precision),
                     "Alarms": f(r.alarm_rate), "Rules": f(rules, 0)}
    return pd.DataFrame(rows).T


def pbc_summary(path, horizon=1826):
    w = rd(path, "pbc_r3_warning_cv_summary.csv")
    return w[w.horizon_days == horizon].set_index("model")


def pbc_warning_table(path):
    w = pbc_summary(path)
    rows = {}
    for lab, m in POLICIES:
        if m not in w.index:
            continue
        r = w.loc[m]
        rules = r["rules_mean"] if m in ("tcdt", "landmark", "filtered", "stage1") else np.nan
        rows[lab] = {"Accuracy": f"{f(r.accuracy_mean)} ({ci(r['accuracy_p2.5'], r['accuracy_p97.5'], sep='--')})",
                     "Sens.": f(r.sensitivity_mean), "Timely": f(r.timely_sensitivity_mean), "Act.": f(r.actionable_90_mean),
                     "Prec.": f(r.precision_mean), "Alarms": f(r.alarm_rate_mean), "Rules": f(rules, 1)}
    return pd.DataFrame(rows).T


def public_table(res):
    a = oulad_table(res["oulad"]); a.index = [("OULAD, hold-out presentation", i) for i in a.index]
    b = pbc_warning_table(res["pbc"]); b.index = [("PBC, repeated cross-validation", i) for i in b.index]
    return pd.concat([a, b])


# ---------------------------------------------------------------------------------------------------------------
# Hazard mode out of sample (Table 8) and paired differences (Table 9)
# ---------------------------------------------------------------------------------------------------------------
HAZ_ROWS = [("Life table (no split)", "km"), ("TCDT, hazard mode", "tcdt_hazard"), ("Person-period tree", "pp_tree"),
            ("Logistic hazard model", "logit_hazard")]


def pbc_hazard_table(path, endpoint="death"):
    s = rd(path, "pbc_r3_hazard_cv_summary.csv")
    s = s[(s.endpoint == endpoint) & (s.interval.astype(str) == "mean")].set_index("model")
    rows = {}
    for lab, m in HAZ_ROWS:
        r = s.loc[m]
        skill = "0" if m == "km" else f"{f(r.scaled_brier_mean)} ({ci(r['scaled_brier_p2.5'], r['scaled_brier_p97.5'])})"
        rows[lab] = {"Brier": f(r.brier_mean, 4), "Skill": skill, "C": f(r.concordance_mean)}
    return pd.DataFrame(rows).T


def hazard_table(res):
    t = pbc_hazard_table(res["pbc"])
    t.columns = ["PBC Brier", "PBC Skill", "PBC C"]
    o = rd(res["oulad"], "oulad_r3_hazard_brier_pooled.csv").set_index("model")
    t["OULAD Brier"] = [f(o.loc[m, "brier_pooled"], 5) for _, m in HAZ_ROWS]
    fn = os.path.join(res["up"], "up_r3_hazard_brier_bootstrap.csv")
    if os.path.exists(fn):
        u = pd.read_csv(fn)
        u = u[(u.design == "rolling") & (u.pool == "2017-2018")].set_index("model")
        t["Student dropout Brier"] = [f(u.loc[m, "brier"]) for _, m in HAZ_ROWS]
    return t


DIFF_ROWS = [("Filtered cascade", "filtered"), ("Landmark cascade", "landmark"), ("Landmark survival trees", "survtree"),
             ("Logistic cascade", "logit"), ("Forest cascade", "forest")]


def diff_table(res):
    rows = {}
    kp = rd(res["synthetic"], "synthetic_r3_key_paired.csv")
    oh = oulad_holdout(res["oulad"])
    wp = rd(res["pbc"], "pbc_r3_warning_cv_paired.csv"); wp = wp[wp.horizon_days == 1826]
    up = None
    if os.path.exists(os.path.join(res["up"], "up_r3_bootstrap.csv")):
        up = rd(res["up"], "up_r3_bootstrap.csv"); up = up[(up.design == "rolling") & (up.pool == "2017-2018")]
    for lab, m in DIFF_ROWS:
        for data in ("Synthetic process", "Student dropout", "OULAD", "PBC"):
            cell = {}
            for met, col in (("accuracy", "Accuracy"), ("timely_sensitivity", "Timely sensitivity")):
                if data == "Synthetic process":
                    r = kp[(kp.metric == met) & (kp.comparison == f"tcdt - {m}")].iloc[0]; v, lo, hi = r.mean_difference, r["p2.5"], r["p97.5"]
                elif data == "Student dropout":
                    if up is None:
                        continue
                    r = up[(up.model == f"tcdt_minus_{m}") & (up.metric == met)].iloc[0]; v, lo, hi = r.estimate, r.lo, r.hi
                elif data == "OULAD":
                    r = oh.loc[f"tcdt_minus_{m}"]; v, lo, hi = r[met], r[f"{met}_lo"], r[f"{met}_hi"]
                else:
                    r = wp[(wp.metric == met) & (wp.comparison == f"tcdt - {m}")].iloc[0]; v, lo, hi = r.mean_difference, r["p2.5"], r["p97.5"]
                cell[col] = f"{fs(v)} ({ci(lo, hi)})"
            if cell:
                rows[(lab, data)] = cell
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------------------------------------------
# Figure 2: fate of the true events
# ---------------------------------------------------------------------------------------------------------------
FATE_ROWS = POLICIES[:6] + POLICIES[7:]          # the first-stage tree is not shown


def fate_data(res):
    """share of events flagged while at risk / only after leaving / never, and accuracy, per panel."""
    panels = {}
    s = rd(res["synthetic"], "synthetic_r3_key_summary.csv").set_index("model")
    panels["a"] = ("Synthetic process", {m: (s.loc[m, "timely_sensitivity_mean"], s.loc[m, "sensitivity_mean"], s.loc[m, "accuracy_mean"]) for m in s.index})
    fn = os.path.join(res["up"], "up_r3_main_table.csv")
    if os.path.exists(fn):
        u = pd.read_csv(fn); u = u[(u.design == "rolling") & (u.pool == "2017-2018")].set_index("model")
        panels["b"] = ("Student dropout, 2017–2018", {m: (u.loc[m, "timely_sensitivity"], u.loc[m, "sensitivity"], u.loc[m, "accuracy"]) for m in u.index})
    else:
        panels["b"] = ("Student dropout (private data not supplied)", {})
    q = oulad_holdout(res["oulad"]); t = oulad_tpt(res["oulad"])
    d = {m: (q.loc[m, "timely_sensitivity"], q.loc[m, "sensitivity"], q.loc[m, "accuracy"]) for m in q.index if not m.startswith("tcdt_minus")}
    d.update({m: (t.loc[m, "timely_sensitivity"], t.loc[m, "sensitivity"], t.loc[m, "accuracy"]) for m in ("tpt", "tpt_path") if m in t.index})
    panels["c"] = ("OULAD, hold-out", d)
    w = pbc_summary(res["pbc"])
    panels["d"] = ("PBC, cross-validation", {m: (w.loc[m, "timely_sensitivity_mean"], w.loc[m, "sensitivity_mean"], w.loc[m, "accuracy_mean"]) for m in w.index})
    return panels


def fate_figure(res, out_stem=None):
    import matplotlib.pyplot as plt
    panels = fate_data(res)
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 5.4), sharex=True)
    C_IN, C_AFTER, C_NEVER = "#0072B2", "#D55E00", "#E6E6E6"
    for ax, key in zip(axes.ravel(), "abcd"):
        title, d = panels[key]
        labs = [l for l, m in FATE_ROWS]
        y = np.arange(len(FATE_ROWS))[::-1]
        for yy, (lab, m) in zip(y, FATE_ROWS):
            if m not in d:
                continue
            timely, sens, acc = d[m]
            ax.barh(yy, timely, color=C_IN, height=0.7)
            ax.barh(yy, sens - timely, left=timely, color=C_AFTER, height=0.7)
            ax.barh(yy, 1 - sens, left=sens, color=C_NEVER, height=0.7)
            ax.text(1.03, yy, f"{acc:.2f}", va="center", fontsize=6.5)
        ax.axhline(y[5] - 0.5, color="#555555", lw=0.6, ls=":")
        ax.set_yticks(y); ax.set_yticklabels(labs if key in "ac" else [""] * len(labs), fontsize=6.5)
        ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_title(f"{key}   {title}", loc="left", fontsize=7.5)
        ax.text(1.02, 1.0, "accuracy", transform=ax.transAxes, fontsize=6, color="#555555")
        ax.tick_params(axis="y", length=0)
    for ax in axes[1]:
        ax.set_xlabel("share of true events")
    from matplotlib.patches import Patch
    fig.legend([Patch(color=C_IN), Patch(color=C_AFTER), Patch(color=C_NEVER)],
               ["flagged while at risk", "flagged after the object had left", "never flagged"], loc="lower center", ncol=3, frameon=False, fontsize=6.5)
    fig.subplots_adjust(left=0.27, right=0.95, top=0.94, bottom=0.13, wspace=0.16, hspace=0.3)
    if out_stem:
        fig.savefig(out_stem + ".pdf"); fig.savefig(out_stem + ".png", dpi=300)
    return fig
