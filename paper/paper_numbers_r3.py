"""paper_numbers_r3.py -- recompute every number that the manuscript reports through a macro, and the cells
of its result tables, from the result files of this run; format each as the manuscript does and compare.

check(RES) returns one row per compared item: kind (macro / table cell), item, manuscript value, value of this
run, status (match, differ, not computed) and the result file it comes from.  The manuscript values below were
copied by script from the preamble and the tables of main.tex (KAIS revision, round 3)."""
import os, re
import numpy as np
import pandas as pd
import paper_tables_r3 as PT

# ------------------------------------------------------------------------------------------------------------
# formatting as in the manuscript
# ------------------------------------------------------------------------------------------------------------
def _num(v, d):
    s = f"{v:.{d}f}"
    if re.fullmatch(r"-0\.?0*", s):
        s = s[1:]
    return s.replace("-", "$-$")

def fmt(v, how):
    if isinstance(v, str):
        return v
    if how.startswith("f"):
        return _num(v, int(how[1:]))
    if how.startswith("s"):                                   # signed
        d = int(how[1:]); s = _num(v, d)
        return s if s.startswith("$-$") else "+" + s
    if how.startswith("ci"):                                  # (lo, hi) -> 'lo to hi'
        d = int(how[2:]); return f"{_num(v[0], d)} to {_num(v[1], d)}"
    if how == "int":
        n = int(round(v)); s = f"{n:,}".replace(",", "\\,")
        return s if n >= 1000 else str(n)
    if how.startswith("pct"):                                 # share -> percent
        return _num(100 * v, int(how[3:]))
    raise ValueError(how)

def norm(s):
    s = str(s).replace("$-$", "-").replace("\\,", "").replace("\\%", "%").replace("$", "").replace("{}", "")
    return re.sub(r"\s+", " ", s).strip()

# ------------------------------------------------------------------------------------------------------------
# readers
# ------------------------------------------------------------------------------------------------------------
class R:
    def __init__(self, res):
        self.res, self.cache = res, {}
    def __call__(self, d, name, **kw):
        key = (d, name)
        if key not in self.cache:
            self.cache[key] = pd.read_csv(os.path.join(self.res[d], name), **kw)
        return self.cache[key]

def row(df, **sel):
    q = df
    for k, v in sel.items():
        q = q[q[k].astype(str) == str(v)]
    assert len(q) == 1, (sel, len(q))
    return q.iloc[0]

# ------------------------------------------------------------------------------------------------------------
# macro specifications: name -> (function of the reader, format, source file)
# ------------------------------------------------------------------------------------------------------------
def specs():
    S = {}
    def m(name, how, src):
        def deco(fn):
            S[name] = (fn, how, src); return fn
        return deco
    def add(name, how, src, fn):
        S[name] = (fn, how, src)

    # ---------------- synthetic ----------------
    ks = lambda r: r("synthetic", "synthetic_r3_key_summary.csv").set_index("model")
    for name, mod, col, how in [("synTcdtAcc", "tcdt", "accuracy_mean", "f3"), ("synLandAcc", "landmark", "accuracy_mean", "f3"),
                                ("synFiltAcc", "filtered", "accuracy_mean", "f3"), ("synSurvAcc", "survtree", "accuracy_mean", "f3"),
                                ("synLogitAcc", "logit", "accuracy_mean", "f3"), ("synForestAcc", "forest", "accuracy_mean", "f3"),
                                ("synTcdtRules", "tcdt", "rules_mean", "f1"), ("synLandRulesExp", "landmark", "rules_mean", "f1"),
                                ("synFiltRulesExp", "filtered", "rules_mean", "f1"), ("synRetroAcc", "retro", "accuracy_mean", "f3"),
                                ("synTptAcc", "tpt", "accuracy_mean", "f3"), ("synRetroTimely", "retro", "timely_sensitivity_mean", "f3"),
                                ("synTptTimely", "tpt", "timely_sensitivity_mean", "f3"), ("synRetroPathAcc", "retro_path", "accuracy_mean", "f3"),
                                ("synTptPathAcc", "tpt_path", "accuracy_mean", "f3"), ("synUnavailPct", "retro_path", "unavailable_mean", "pct0")]:
        add(name, how, "synthetic_r3_key_summary.csv", lambda r, mod=mod, col=col: ks(r).loc[mod, col])
    def rec(r):
        d = r("synthetic", "synthetic_recovery.csv"); g = d[(d.scenario == "key") & (d.n == 2000)].sum(numeric_only=True)
        return ", ".join(fmt(g[f"key_t{k}"] / g[f"subtrees_t{k}"], "pct0") + "\\%" for k in range(1, 4)) + \
            " and " + fmt(g["key_t4"] / g["subtrees_t4"], "pct0") + "\\%"
    add("synStartLarge", "raw", "synthetic_recovery.csv", rec)
    nul = lambda r: r("synthetic", "synthetic_recovery.csv").query("scenario == 'null_early'")
    add("synNullReps", "int", "synthetic_recovery.csv", lambda r: len(nul(r)))
    add("synNullSplitReps", "int", "synthetic_recovery.csv", lambda r: int((nul(r).split_t1 > 0).sum()))
    add("synNullSplitPct", "pct1", "synthetic_recovery.csv", lambda r: (nul(r).split_t1 > 0).mean())
    def wil(r):
        k, n = int((nul(r).split_t1 > 0).sum()), len(nul(r)); z = 1.959964; p = k / n; dd = 1 + z * z / n
        c, h = (p + z * z / (2 * n)) / dd, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / dd
        return f"{fmt(c - h, 'pct1')}\\% to {fmt(c + h, 'pct1')}\\%"
    add("synNullSplitCI", "raw", "synthetic_recovery.csv", wil)
    pt = lambda r, sc, cell: row(r("synthetic", "synthetic_r3_paper_table.csv"), scenario=sc, cell=cell)
    for name, sc, cell, col, how in [("synHMainBetter", "H", "K4_e50", "share_tcdt_better_acc", "pct0"),
                                     ("synHMainDAcc", "H", "K4_e50", "d_acc_filtered", "s3"),
                                     ("synHMainDTimely", "H", "K4_e50", "d_timely_filtered", "s3"),
                                     ("synHSixDAcc", "H", "K6_e50", "d_acc_filtered", "s3"),
                                     ("synHExitDAcc", "H", "K4_e50_exit20", "d_acc_filtered", "s3"),
                                     ("synHShiftDAcc", "H", "K4_e50_shift", "d_acc_filtered", "s3"),
                                     ("synHSmallDAcc", "H", "K4_e50_n500", "d_acc_filtered", "s3"),
                                     ("synHLargeDAcc", "H", "K4_e50_n2000", "d_acc_filtered", "s3"),
                                     ("synHRareDAcc", "H", "K4_e15", "d_acc_filtered", "s3"),
                                     ("synHFiltDriverShare", "H", "K4_e50", "filtered_driver_share", "pct0"),
                                     ("synHMainRulesFiltExp", "H", "K4_e50", "rules_filtered", "f0"),
                                     ("synHMainRulesTcdt", "H", "K4_e50", "rules_tcdt", "f0"),
                                     ("synPMainDAcc", "P", "K4_e50", "d_acc_filtered", "s3"),
                                     ("synPSixDAcc", "P", "K6_e50", "d_acc_filtered", "s3"),
                                     ("synPSmallDAcc", "P", "K4_e50_n500", "d_acc_filtered", "s3"),
                                     ("synPSixRareDTimely", "P", "K6_e15", "d_timely_filtered", "s3"),
                                     ("synPMainRulesFiltExp", "P", "K4_e50", "rules_filtered", "f0"),
                                     ("synPMainRulesTcdt", "P", "K4_e50", "rules_tcdt", "f0")]:
        add(name, how, "synthetic_r3_paper_table.csv", lambda r, sc=sc, cell=cell, col=col: pt(r, sc, cell)[col])
    add("synHMainDAccCI", "ci3", "synthetic_r3_paper_table.csv", lambda r: (pt(r, "H", "K4_e50")["d_acc_filtered_p2.5"], pt(r, "H", "K4_e50")["d_acc_filtered_p97.5"]))
    add("synHMainDTimelyCI", "ci3", "synthetic_r3_paper_table.csv", lambda r: (pt(r, "H", "K4_e50")["d_timely_filtered_p2.5"], pt(r, "H", "K4_e50")["d_timely_filtered_p97.5"]))
    add("synHDriverRecovered", "pct0", "synthetic_r3_hp_structure_summary.csv",
        lambda r: row(r("synthetic", "synthetic_r3_hp_structure_summary.csv"), scenario="H", cell="K4_e50")["recovered_t2"])
    cap = lambda r, sc: row(r("synthetic", "synthetic_r3_capacity40_paired.csv"), scenario=sc, cell="K4_e50", metric="accuracy", comparison="tcdt - filtered")
    add("synHCapDAcc", "s3", "synthetic_r3_capacity40_paired.csv", lambda r: cap(r, "H").mean_difference)
    add("synHCapDAccCI", "ci3", "synthetic_r3_capacity40_paired.csv", lambda r: (cap(r, "H")["p2.5"], cap(r, "H")["p97.5"]))
    add("synPCapDAcc", "s3", "synthetic_r3_capacity40_paired.csv", lambda r: cap(r, "P").mean_difference)
    add("synPCapDAccCI", "ci3", "synthetic_r3_capacity40_paired.csv", lambda r: (cap(r, "P")["p2.5"], cap(r, "P")["p97.5"]))

    # ---------------- OULAD ----------------
    ho = lambda r, **kw: PT.oulad_holdout(r.res["oulad"], **kw)
    tp = lambda r: PT.oulad_tpt(r.res["oulad"])
    for name, mod, col in [("ouTcdtAccR", "tcdt", "accuracy"), ("ouTcdtTimelyR", "tcdt", "timely_sensitivity"),
                           ("ouLogitAccR", "logit", "accuracy"), ("ouForestAccR", "forest", "accuracy"),
                           ("ouRetroAccR", "retro", "accuracy"), ("ouRetroTimelyR", "retro", "timely_sensitivity"),
                           ("ouTcdtAct", "tcdt", "actionable_14"), ("ouLandAct", "landmark", "actionable_14"),
                           ("ouLogitAct", "logit", "actionable_14"), ("ouForestAct", "forest", "actionable_14"),
                           ("ouDLandAcc", "tcdt_minus_landmark", "accuracy"), ("ouDFiltAcc", "tcdt_minus_filtered", "accuracy"),
                           ("ouDFiltTimely", "tcdt_minus_filtered", "timely_sensitivity")]:
        add(name, "s3" if mod.startswith("tcdt_minus") else "f3", "oulad_r3_holdout.csv", lambda r, mod=mod, col=col: ho(r).loc[mod, col])
    add("ouDLandAccCI", "ci3", "oulad_r3_holdout.csv", lambda r: tuple(ho(r).loc["tcdt_minus_landmark", ["accuracy_lo", "accuracy_hi"]]))
    add("ouDFiltAccCI", "ci3", "oulad_r3_holdout.csv", lambda r: tuple(ho(r).loc["tcdt_minus_filtered", ["accuracy_lo", "accuracy_hi"]]))
    add("ouDFiltTimelyCI", "ci3", "oulad_r3_holdout.csv", lambda r: tuple(ho(r).loc["tcdt_minus_filtered", ["timely_sensitivity_lo", "timely_sensitivity_hi"]]))
    add("ouTptAcc", "f3", "oulad_r3_tpt_holdout.csv", lambda r: tp(r).loc["tpt", "accuracy"])
    add("ouTptPathTimely", "f3", "oulad_r3_tpt_holdout.csv", lambda r: tp(r).loc["tpt_path", "timely_sensitivity"])
    add("ouTptUnavailPct", "pct1", "oulad_r3_tpt_structure.csv", lambda r: row(r("oulad", "oulad_r3_tpt_structure.csv"), variant="full")["unavailable_tpt_path"])
    sf = lambda r: ho(r, variant="scorefree")
    add("ouNfTcdtAccR", "f3", "oulad_r3_holdout.csv", lambda r: sf(r).loc["tcdt", "accuracy"])
    add("ouNfTcdtTimelyR", "f3", "oulad_r3_holdout.csv", lambda r: sf(r).loc["tcdt", "timely_sensitivity"])
    for name, mod in [("ouNfDLandAcc", "landmark"), ("ouNfDForestAcc", "forest"), ("ouNfDFiltAcc", "filtered"), ("ouNfDLogitAcc", "logit")]:
        add(name, "s3", "oulad_r3_holdout.csv", lambda r, mod=mod: sf(r).loc[f"tcdt_minus_{mod}", "accuracy"])
    add("ouNfDLandAccCI", "ci3", "oulad_r3_holdout.csv", lambda r: tuple(sf(r).loc["tcdt_minus_landmark", ["accuracy_lo", "accuracy_hi"]]))
    add("ouNfDForestAccCI", "ci3", "oulad_r3_holdout.csv", lambda r: tuple(sf(r).loc["tcdt_minus_forest", ["accuracy_lo", "accuracy_hi"]]))
    add("ouDelaySevenAcc", "f3", "oulad_r3_holdout.csv", lambda r: ho(r, variant="delay7").loc["tcdt", "accuracy"])
    add("ouDelayTwentyOneAcc", "f3", "oulad_r3_holdout.csv", lambda r: ho(r, variant="delay21").loc["tcdt", "accuracy"])
    add("ouNewTcdtAcc", "f3", "oulad_r3_holdout.csv", lambda r: ho(r, subgroup="new_students").loc["tcdt", "accuracy"])
    add("ouRetTcdtAcc", "f3", "oulad_r3_holdout.csv", lambda r: ho(r, subgroup="returning_students").loc["tcdt", "accuracy"])
    add("ouEntryTcdtTimely", "f3", "oulad_r3_holdout.csv", lambda r: ho(r, subgroup="entry_population(+1160)").loc["tcdt", "timely_sensitivity"])
    add("ouLabTcdtAcc", "f3", "oulad_r3_holdout.csv", lambda r: ho(r, split="train 2013B+2013J").loc["tcdt", "accuracy"])
    add("ouLabTcdtTimely", "f3", "oulad_r3_holdout.csv", lambda r: ho(r, split="train 2013B+2013J").loc["tcdt", "timely_sensitivity"])
    add("ouWdRate", "f3", "oulad_r3_holdout.csv", lambda r: ho(r, target="withdrawn").loc["tcdt", "alarm_rate"])
    ep = lambda r, t, mod: row(r("oulad", "oulad_r3_endpoints_prevtau.csv"), variant="full", target=t, model=mod)
    add("ouWdTcdtBal", "f3", "oulad_r3_endpoints_prevtau.csv", lambda r: ep(r, "withdrawn", "tcdt").balanced_accuracy)
    add("ouWdLogitBal", "f3", "oulad_r3_endpoints_prevtau.csv", lambda r: ep(r, "withdrawn", "logit").balanced_accuracy)
    add("ouFailTcdtBal", "f3", "oulad_r3_holdout.csv", lambda r: ho(r, target="fail").loc["tcdt", "balanced_accuracy"])
    add("ouFailLogitBal", "f3", "oulad_r3_holdout.csv", lambda r: ho(r, target="fail").loc["logit", "balanced_accuracy"])
    gc = lambda r, mod: row(r("oulad", "oulad_r3_gcv_summary.csv"), variant="full", model=mod)
    add("ouGTcdtAcc", "f3", "oulad_r3_gcv_summary.csv", lambda r: gc(r, "tcdt").accuracy)
    add("ouGLogitAcc", "f3", "oulad_r3_gcv_summary.csv", lambda r: gc(r, "logit").accuracy)
    stc = lambda r, mod: row(r("oulad", "oulad_r3_structure.csv"), analysis="information", variant="full", target="withdrawn_or_fail", split="main", model=mod)
    add("ouTcdtRulesN", "f0", "oulad_r3_structure.csv", lambda r: stc(r, "tcdt").rules)
    add("ouLandRulesN", "f0", "oulad_r3_structure.csv", lambda r: stc(r, "landmark").rules)
    add("ouFiltRulesN", "f0", "oulad_r3_structure.csv", lambda r: stc(r, "filtered").rules)
    op = lambda r: r("oulad", "oulad_r3_operating_interpolated.csv").set_index("model")["actionable_14_at_0.2"]
    add("ouOpTcdt", "f3", "oulad_r3_operating_interpolated.csv", lambda r: op(r)["tcdt"])
    add("ouOpOthersMin", "f3", "oulad_r3_operating_interpolated.csv", lambda r: op(r).drop("tcdt").min())
    add("ouOpOthersMax", "f3", "oulad_r3_operating_interpolated.csv", lambda r: op(r).drop("tcdt").max())
    cal = lambda r: r("oulad", "oulad_r3_calendar.csv").query("code_presentation == '2014B'")["days_from_label_end_to_first_2014J_decision"]
    add("ouCalMin", "int", "oulad_r3_calendar.csv", lambda r: cal(r).min())
    add("ouCalMax", "int", "oulad_r3_calendar.csv", lambda r: cal(r).max())
    pop = lambda r: r("oulad", "oulad_r3_population.csv").set_index("quantity")["value"]
    for name, q in [("ouTest", "test_registrations_at_risk_day30"), ("ouTestEvents", "test_events_withdrawn_or_fail"),
                    ("ouTestStudents", "test_students"), ("ouMultiReg", "test_students_with_several_test_registrations"),
                    ("ouRetReg", "test_registrations_of_returning_students"), ("ouEarlyTest", "test_withdrawn_day1_to_30"),
                    ("ouTrain", "train_registrations_at_risk_day30")]:
        add(name, "int", "oulad_r3_population.csv", lambda r, q=q: pop(r)[q])
    p2 = lambda r: row(r("oulad", "r2/oulad_population.csv"), split="all", code_module="ALL")
    add("ouReg", "int", "r2/oulad_population.csv (oulad_analysis.py)", lambda r: p2(r).registrations)
    add("ouExcl", "int", "r2/oulad_population.csv (oulad_analysis.py)", lambda r: p2(r).excluded_unregistered_by_day0)
    add("ouRiskOne", "int", "r2/oulad_population.csv (oulad_analysis.py)", lambda r: p2(r).at_risk_t1)
    add("ouRiskFour", "int", "r2/oulad_population.csv (oulad_analysis.py)", lambda r: p2(r).at_risk_t4)
    lk = lambda r: r("oulad", "r2/oulad_leakage_check.csv").set_index("check")["value"]
    add("ouLeakN", "int", "r2/oulad_leakage_check.csv (oulad_analysis.py)", lambda r: float(lk(r)["sampled_test_registrations"]))
    add("ouLeakDecided", "int", "r2/oulad_leakage_check.csv (oulad_analysis.py)", lambda r: float(lk(r)["decided_at_t1_or_t2"]))
    hb = lambda r: r("oulad", "oulad_r3_hazard_brier_pooled.csv").set_index("model")
    add("ouHBTcdt", "f5", "oulad_r3_hazard_brier_pooled.csv", lambda r: hb(r).loc["tcdt_hazard", "brier_pooled"])
    add("ouHBKm", "f5", "oulad_r3_hazard_brier_pooled.csv", lambda r: hb(r).loc["km", "brier_pooled"])
    add("ouHBPp", "f5", "oulad_r3_hazard_brier_pooled.csv", lambda r: hb(r).loc["pp_tree", "brier_pooled"])
    add("ouHBLogit", "f5", "oulad_r3_hazard_brier_pooled.csv", lambda r: hb(r).loc["logit_hazard", "brier_pooled"])
    add("ouHBDKm", "f5", "oulad_r3_hazard_brier_pooled.csv", lambda r: hb(r).loc["tcdt_hazard_minus_km", "brier_pooled"])
    add("ouHBDKmCI", "ci5", "oulad_r3_hazard_brier_pooled.csv", lambda r: tuple(hb(r).loc["tcdt_hazard_minus_km", ["lo", "hi"]]))

    # ---------------- PBC ----------------
    km = lambda r: r("pbc", "pbc_r3_hazard_km_check.csv")
    add("pbcKmMaxDiff", "raw", "pbc_r3_hazard_km_check.csv",
        lambda r: (lambda v: "$0$" if v == 0 else "$%.1f\\times10^{%d}$" % (v / 10 ** np.floor(np.log10(v)), np.floor(np.log10(v))))(float(km(r).abs_diff_tree_vs_km.max())))
    add("pbcKmFour", "f6", "pbc_r3_hazard_km_check.csv", lambda r: row(km(r), endpoint="death", decision_time=4).survival_censoring_aware_tree)
    add("pbcOldFour", "f6", "pbc_r3_hazard_km_check.csv", lambda r: row(km(r), endpoint="death", decision_time=4).survival_previous_procedure)
    add("pbcKmFourComp", "f6", "pbc_r3_hazard_km_check.csv", lambda r: row(km(r), endpoint="death_or_transplant", decision_time=4).survival_censoring_aware_tree)
    add("pbcOldFourComp", "f6", "pbc_r3_hazard_km_check.csv", lambda r: row(km(r), endpoint="death_or_transplant", decision_time=4).survival_previous_procedure)
    add("pbcCensInInterval", "int", "pbc_r3_hazard_risk_sets.csv", lambda r: r("pbc", "pbc_r3_hazard_risk_sets.csv").query("endpoint == 'death'").censored_in_interval.sum())
    add("pbcN", "int", "pbc_r3_hazard_risk_sets.csv", lambda r: row(r("pbc", "pbc_r3_hazard_risk_sets.csv"), endpoint="death", decision_time=1).at_risk)
    pp = lambda r: r("pbc", "pbc_r3_population.csv").set_index("quantity")["value"]
    for name, q in [("pbcVisits", "visits"), ("pbcResolved", "resolved_5y"), ("pbcUnresolved", "unresolved_5y"), ("pbcEvents", "deaths_5y")]:
        add(name, "int", "pbc_r3_population.csv (notebook)", lambda r, q=q: pp(r)[q])
    hs = lambda r, mod: row(r("pbc", "pbc_r3_hazard_cv_summary.csv"), endpoint="death", model=mod, interval="mean")
    add("pbcHTcdtScaled", "f3", "pbc_r3_hazard_cv_summary.csv", lambda r: hs(r, "tcdt_hazard").scaled_brier_mean)
    add("pbcHTcdtScaledCI", "ci3", "pbc_r3_hazard_cv_summary.csv", lambda r: (hs(r, "tcdt_hazard")["scaled_brier_p2.5"], hs(r, "tcdt_hazard")["scaled_brier_p97.5"]))
    add("pbcHTcdtC", "f3", "pbc_r3_hazard_cv_summary.csv", lambda r: hs(r, "tcdt_hazard").concordance_mean)
    add("pbcHPpC", "f3", "pbc_r3_hazard_cv_summary.csv", lambda r: hs(r, "pp_tree").concordance_mean)
    add("pbcHLogitC", "f3", "pbc_r3_hazard_cv_summary.csv", lambda r: hs(r, "logit_hazard").concordance_mean)
    add("pbcHLogitScaled", "f3", "pbc_r3_hazard_cv_summary.csv", lambda r: hs(r, "logit_hazard").scaled_brier_mean)
    hg = lambda r: row(r("pbc", "pbc_r3_hazard_cv_paired.csv"), endpoint="death", interval="mean", metric="scaled_brier", comparison="tcdt_hazard - tcdt_hazard_grid")
    add("pbcHDGridScaled", "f3", "pbc_r3_hazard_cv_paired.csv", lambda r: hg(r).mean_difference)
    add("pbcHDGridScaledCI", "ci3", "pbc_r3_hazard_cv_paired.csv", lambda r: (hg(r)["p2.5"], hg(r)["p97.5"]))
    ws = lambda r: PT.pbc_summary(r.res["pbc"])
    for name, mod, col in [("pbcTcdtAccR", "tcdt", "accuracy_mean"), ("pbcTcdtTimelyR", "tcdt", "timely_sensitivity_mean"),
                           ("pbcTcdtAct", "tcdt", "actionable_90_mean"), ("pbcLogitAccR", "logit", "accuracy_mean"),
                           ("pbcForestAccR", "forest", "accuracy_mean"), ("pbcRetroAccR", "retro", "accuracy_mean"),
                           ("pbcRetroTimelyR", "retro", "timely_sensitivity_mean"), ("pbcRetroPathTimelyR", "retro_path", "timely_sensitivity_mean"),
                           ("pbcTptAccR", "tpt", "accuracy_mean"), ("pbcTptTimelyR", "tpt", "timely_sensitivity_mean"),
                           ("pbcTptPathTimelyR", "tpt_path", "timely_sensitivity_mean")]:
        add(name, "f3", "pbc_r3_warning_cv_summary.csv", lambda r, mod=mod, col=col: ws(r).loc[mod, col])
    cs = lambda r, mod: row(r("pbc", "pbc_r3_capacity_summary.csv"), capacity=0.2, model=mod)
    for name, mod in [("pbcCapTwentyTcdtPrec", "tcdt"), ("pbcCapTwentyLogitPrec", "logit"), ("pbcCapTwentyForestPrec", "forest")]:
        add(name, "f3", "pbc_r3_capacity_summary.csv", lambda r, mod=mod: cs(r, mod).precision_mean)

    # ---------------- student dropout ----------------
    mt = lambda r, d, pool, mod: row(r("up", "up_r3_main_table.csv"), design=d, pool=pool, model=mod)
    R18 = lambda r, mod: mt(r, "rolling", "2017-2018", mod)
    for name, mod, col in [("upRTcdtAcc", "tcdt", "accuracy"), ("upRTcdtTimely", "tcdt", "timely_sensitivity"),
                           ("upRTcdtPrec", "tcdt", "precision"), ("upRTcdtRate", "tcdt", "alarm_rate"),
                           ("upRLandRate", "landmark", "alarm_rate"), ("upRForestAcc", "forest", "accuracy"),
                           ("upRForestPrec", "forest", "precision"), ("upRRetroAcc", "retro", "accuracy"),
                           ("upRTptAcc", "tpt", "accuracy"), ("upRRetroTimely", "retro", "timely_sensitivity"),
                           ("upRRetroPathAcc", "retro_path", "accuracy"), ("upRTptPathAcc", "tpt_path", "accuracy")]:
        add(name, "f3", "up_r3_main_table.csv", lambda r, mod=mod, col=col: R18(r, mod)[col])
    add("upRTcdtAccCI", "ci3", "up_r3_main_table.csv", lambda r: (R18(r, "tcdt").accuracy_lo, R18(r, "tcdt").accuracy_hi))
    add("upRN", "int", "up_r3_main_table.csv", lambda r: R18(r, "tcdt").n)
    add("upREvents", "int", "up_r3_main_table.csv", lambda r: R18(r, "tcdt").events)
    add("upSTcdtAcc", "f3", "up_r3_main_table.csv", lambda r: mt(r, "rolling", "2019", "tcdt").accuracy)
    add("upSLandAcc", "f3", "up_r3_main_table.csv", lambda r: mt(r, "rolling", "2019", "landmark").accuracy)
    bt = lambda r, mod, met: row(r("up", "up_r3_bootstrap.csv"), design="rolling", pool="2017-2018", model=mod, metric=met)
    for name, met in [("upRDLandAcc", "accuracy"), ("upRDLandPrec", "precision"), ("upRDLandTimely", "timely_sensitivity")]:
        add(name, "s3", "up_r3_bootstrap.csv", lambda r, met=met: bt(r, "tcdt_minus_landmark", met).estimate)
        add(name + "CI", "ci3", "up_r3_bootstrap.csv", lambda r, met=met: (bt(r, "tcdt_minus_landmark", met).lo, bt(r, "tcdt_minus_landmark", met).hi))
    cm = lambda r, mod: row(r("up", "up_r3_capacity_metrics.csv"), capacity=0.3, pool="2017-2018", model=mod)
    for name, mod, col in [("upCapTcdtRate", "tcdt", "alarm_rate"), ("upCapTcdtTimely", "tcdt", "timely_sensitivity"),
                           ("upCapTcdtPrec", "tcdt", "precision"), ("upCapLandRate", "landmark", "alarm_rate"),
                           ("upCapLandTimely", "landmark", "timely_sensitivity"), ("upCapLandPrec", "landmark", "precision")]:
        add(name, "f3", "up_r3_capacity_metrics.csv", lambda r, mod=mod, col=col: cm(r, mod)[col])
    hbu = lambda r, mod: row(r("up", "up_r3_hazard_brier_bootstrap.csv"), design="rolling", pool="2017-2018", model=mod)
    for name, mod in [("upHBTcdt", "tcdt_hazard"), ("upHBKm", "km"), ("upHBPp", "pp_tree"), ("upHBLogit", "logit_hazard"), ("upHBDKm", "tcdt_hazard_minus_km")]:
        add(name, "f3", "up_r3_hazard_brier_bootstrap.csv", lambda r, mod=mod: hbu(r, mod).brier)
    add("upHBDKmCI", "ci3", "up_r3_hazard_brier_bootstrap.csv", lambda r: (hbu(r, "tcdt_hazard_minus_km").lo, hbu(r, "tcdt_hazard_minus_km").hi))
    hc = lambda r: row(r("up", "up_r3_hazard_brier_calibration.csv"), design="rolling", pool="2017-2018", interval="all")
    add("upHObs", "f3", "up_r3_hazard_brier_calibration.csv", lambda r: hc(r).observed_hazard)
    add("upHPredLogit", "f3", "up_r3_hazard_brier_calibration.csv", lambda r: hc(r).pred_logit_hazard)
    add("upHPredPp", "f3", "up_r3_hazard_brier_calibration.csv", lambda r: hc(r).pred_pp_tree)
    cc = lambda r: r("up", "up_r3_calendar_checks.csv").iloc[0]
    add("upN", "int", "up_r3_calendar_checks.csv", lambda r: cc(r).students)
    add("upEvents", "int", "up_r3_calendar_checks.csv", lambda r: cc(r).events_8sem)
    add("upEventRatePct", "pct0", "up_r3_calendar_checks.csv", lambda r: cc(r).events_8sem / cc(r).students)
    add("upPassive", "int", "up_r3_calendar_checks.csv", lambda r: cc(r).with_passive_semester)
    co = lambda r: r("up", "up_r3_calendar_cohorts.csv")
    add("upDropAny", "int", "up_r3_calendar_cohorts.csv", lambda r: co(r).dropout_any.sum())
    add("upLeaveFirstFourPct", "pct0", "up_r3_calendar_checks.csv", lambda r: cc(r).events_with_active_semesters_le_4 / co(r).dropout_any.sum())
    add("upStillC", "int", "up_r3_calendar_cohorts.csv", lambda r: row(co(r), cohort=2019).still_enrolled_at_extraction)
    add("upNdev", "int", "up_r3_calendar_cohorts.csv", lambda r: co(r).query("cohort <= 2016").students.sum())
    add("upEvDev", "int", "up_r3_calendar_cohorts.csv", lambda r: co(r).query("cohort <= 2016").events_8sem.sum())
    lr = lambda r: r("up", "up_r3_label_resolution_at_freeze.csv").query("design == 'retrospective'")
    add("upUnresolvedLabels", "int", "up_r3_label_resolution_at_freeze.csv", lambda r: lr(r).labels_unresolved_at_freeze_no_gap.sum())
    add("upUnresolvedEvents", "int", "up_r3_label_resolution_at_freeze.csv", lambda r: lr(r).events_unresolved_at_freeze_no_gap.sum())
    fa = lambda r: row(r("up", "up_r3_false_alarms.csv"), evaluation="rolling", cohort="all")
    add("upFAR", "int", "up_r3_false_alarms.csv", lambda r: fa(r).false_alarms)
    add("upFARStill", "int", "up_r3_false_alarms.csv", lambda r: fa(r).still_enrolled_at_extraction)
    add("upFARStillC", "int", "up_r3_false_alarms.csv", lambda r: row(r("up", "up_r3_false_alarms.csv"), evaluation="rolling", cohort="2019").still_enrolled_at_extraction)
    sy = lambda r, d: row(r("up", "up_r3_stage_yield.csv"), design=d, pool="2017-2019", model="tcdt")
    add("upYAlarms", "int", "up_r3_stage_yield.csv", lambda r: sy(r, "rolling").alarms)
    add("upYOne", "int", "up_r3_stage_yield.csv", lambda r: sy(r, "rolling").true_alarms_t1 + sy(r, "rolling").false_alarms_t1)
    add("upYLaterTrue", "int", "up_r3_stage_yield.csv", lambda r: sy(r, "rolling").true_alarms_after_t1)
    add("upYLaterFalse", "int", "up_r3_stage_yield.csv", lambda r: sy(r, "rolling").false_alarms_after_t1)
    add("upYOldAlarms", "int", "up_r3_stage_yield.csv", lambda r: sy(r, "retrospective").alarms)
    add("upYOldOne", "int", "up_r3_stage_yield.csv", lambda r: sy(r, "retrospective").true_alarms_t1 + sy(r, "retrospective").false_alarms_t1)
    add("upYOldLaterTrue", "int", "up_r3_stage_yield.csv", lambda r: sy(r, "retrospective").true_alarms_after_t1)
    add("upYOldLaterFalse", "int", "up_r3_stage_yield.csv", lambda r: sy(r, "retrospective").false_alarms_after_t1)
    us = lambda r: r("up", "up_r3_structure.csv").query("design == 'rolling' and model == 'tcdt'").sort_values("test_cohort")
    add("upRSplits", "raw", "up_r3_structure.csv", lambda r: "/".join(str(int(v)) for v in us(r).splits))
    add("upRRules", "raw", "up_r3_structure.csv", lambda r: "/".join(str(int(v)) for v in us(r).rules))
    def chem(r):
        s = r("up", "up_r3_root_stability.csv"); s = s[s.name == "General and inorganic chemistry"].sort_values("test_cohort")
        return ", ".join(fmt(v, "pct0") + "\\%" for v in s.frequency)
    add("upRootChemPcts", "raw", "up_r3_root_stability.csv", chem)
    tr = lambda r: r("up", "up_r3_tree_2010_2015.csv").set_index("quantity")["value"]
    for name in ("upTwoN", "upTwoSplits", "upTwoCells", "upTwoFlag", "upTwoRelevant", "upTwoFlagAN", "upTwoFlagBN", "upTwoFlagCN"):
        add(name, "int", "up_r3_tree_2010_2015.csv (notebook)", lambda r, name=name: tr(r)[name])
    for name in ("upTwoFlagAPct", "upTwoFlagBPct"):
        add(name, "pct0", "up_r3_tree_2010_2015.csv (notebook)", lambda r, name=name: tr(r)[name])
    hz = lambda r: r("up", "r2/up_hazard_stage1_cells.csv")
    add("upCellHighN", "int", "r2/up_hazard_stage1_cells.csv (up_analysis.py)", lambda r: row(hz(r), rule="Materials science: not completed").n)
    add("upCellHighHaz", "f3", "r2/up_hazard_stage1_cells.csv (up_analysis.py)", lambda r: row(hz(r), rule="Materials science: not completed").hazard_t1)
    add("upCellLowN", "int", "r2/up_hazard_stage1_cells.csv (up_analysis.py)", lambda r: hz(r).sort_values("hazard_t1").iloc[0].n)
    add("upCellLowHaz", "f3", "r2/up_hazard_stage1_cells.csv (up_analysis.py)", lambda r: hz(r).sort_values("hazard_t1").iloc[0].hazard_t1)
    # ---------------- synthetic extra checks (numbers written in the text, not macros) ----------------
    ex = lambda r: PT.synthetic_extra_values(r.res["synthetic"])
    add("text:synDepthDAcc", "s3", "synthetic_r3_extra_depth_policies.csv", lambda r: ex(r)["depth_d_acc"])
    add("text:synDepthDAccCI", "ci3", "synthetic_r3_extra_depth_policies.csv", lambda r: ex(r)["depth_d_acc_ci"])
    add("text:synDepthBetter", "int", "synthetic_r3_extra_depth_policies.csv", lambda r: ex(r)["depth_tcdt_better"])
    add("text:synDepthDTimely", "s3", "synthetic_r3_extra_depth_policies.csv", lambda r: ex(r)["depth_d_timely"])
    add("text:synDepthRulesFilt", "f0", "synthetic_r3_extra_depth_policies.csv", lambda r: ex(r)["depth_rules_filtered3"])
    add("text:synDepthRulesTcdt", "f0", "synthetic_r3_extra_depth_policies.csv", lambda r: ex(r)["depth_rules_tcdt2"])
    add("text:synWeakDAccH", "f3", "synthetic_r3_extra_weak_policies.csv", lambda r: ex(r)["weak_d_acc_H"])
    add("text:synWeakDAccP", "f3", "synthetic_r3_extra_weak_policies.csv", lambda r: ex(r)["weak_d_acc_P"])
    # OULAD, TpT timely sensitivity at the end of the window (macro added in the revised source)
    add("ouTptTimely", "f3", "oulad_r3_tpt_holdout.csv", lambda r: tp(r).loc["tpt", "timely_sensitivity"])
    return S

# numbers of the text (Section 6.1, checks of process H) that are not macros, copied from main.tex
MANUSCRIPT_TEXT = {"text:synDepthDAcc": "+0.034", "text:synDepthDAccCI": "$-$0.015 to 0.080", "text:synDepthBetter": "90",
                   "text:synDepthDTimely": "+0.070", "text:synDepthRulesFilt": "304", "text:synDepthRulesTcdt": "17",
                   "text:synWeakDAccH": "$-$0.003", "text:synWeakDAccP": "$-$0.001"}

# macros that come from the preparation of the private extract (before the pseudonymised tables) -- not recomputable
NOT_RECOMPUTABLE = {"upRecords": "count of the raw extract before exclusions (data preparation, not in the tables)",
                    "upExclRepeat": "exclusion count of the raw extract (data preparation)",
                    "upExclNoCourse": "exclusion count of the raw extract (data preparation)"}


# ------------------------------------------------------------------------------------------------------------
# manuscript values (copied by script from main.tex)
# ------------------------------------------------------------------------------------------------------------
MANUSCRIPT_MACROS = {'ouCalMax': '38',
 'ouCalMin': '31',
 'ouDFiltAcc': '$-$0.020',
 'ouDFiltAccCI': '$-$0.028 to $-$0.012',
 'ouDFiltTimely': '+0.093',
 'ouDFiltTimelyCI': '0.082 to 0.105',
 'ouDLandAcc': '+0.018',
 'ouDLandAccCI': '0.011 to 0.025',
 'ouDelaySevenAcc': '0.692',
 'ouDelayTwentyOneAcc': '0.657',
 'ouEarlyTest': '1\\,160',
 'ouEntryTcdtTimely': '0.602',
 'ouExcl': '3\\,097',
 'ouFailLogitBal': '0.789',
 'ouFailTcdtBal': '0.741',
 'ouFiltRulesN': '85',
 'ouForestAccR': '0.712',
 'ouForestAct': '0.757',
 'ouGLogitAcc': '0.770',
 'ouGTcdtAcc': '0.684',
 'ouHBDKm': '$-$0.00078',
 'ouHBDKmCI': '$-$0.00109 to $-$0.00050',
 'ouHBKm': '0.04680',
 'ouHBLogit': '0.04575',
 'ouHBPp': '0.04596',
 'ouHBTcdt': '0.04602',
 'ouLabTcdtAcc': '0.651',
 'ouLabTcdtTimely': '0.796',
 'ouLandAct': '0.774',
 'ouLandRulesN': '31',
 'ouLeakDecided': '95',
 'ouLeakN': '200',
 'ouLogitAccR': '0.741',
 'ouLogitAct': '0.723',
 'ouMultiReg': '346',
 'ouNewTcdtAcc': '0.659',
 'ouNfDFiltAcc': '$-$0.012',
 'ouNfDForestAcc': '$-$0.004',
 'ouNfDForestAccCI': '$-$0.013 to 0.005',
 'ouNfDLandAcc': '+0.001',
 'ouNfDLandAccCI': '$-$0.005 to 0.008',
 'ouNfDLogitAcc': '$-$0.033',
 'ouNfTcdtAccR': '0.670',
 'ouNfTcdtTimelyR': '0.729',
 'ouOpOthersMax': '0.401',
 'ouOpOthersMin': '0.358',
 'ouOpTcdt': '0.374',
 'ouReg': '32\\,593',
 'ouRetReg': '1\\,282',
 'ouRetTcdtAcc': '0.681',
 'ouRetroAccR': '0.869',
 'ouRetroTimelyR': '0.415',
 'ouRiskFour': '23\\,275',
 'ouRiskOne': '27\\,466',
 'ouTcdtAccR': '0.662',
 'ouTcdtAct': '0.746',
 'ouTcdtRulesN': '37',
 'ouTcdtTimelyR': '0.789',
 'ouTest': '9\\,203',
 'ouTestEvents': '3\\,746',
 'ouTestStudents': '8\\,857',
 'ouTptAcc': '0.875',
 'ouTptPathTimely': '0.417',
 'ouTptTimely': '0.417',
 'ouTptUnavailPct': '16.1',
 'ouTrain': '18\\,263',
 'ouWdLogitBal': '0.633',
 'ouWdRate': '0.012',
 'ouWdTcdtBal': '0.619',
 'pbcCapTwentyForestPrec': '0.841',
 'pbcCapTwentyLogitPrec': '0.859',
 'pbcCapTwentyTcdtPrec': '0.723',
 'pbcCensInInterval': '12',
 'pbcEvents': '88',
 'pbcForestAccR': '0.851',
 'pbcHDGridScaled': '$-$0.004',
 'pbcHDGridScaledCI': '$-$0.044 to 0.030',
 'pbcHLogitC': '0.870',
 'pbcHLogitScaled': '0.228',
 'pbcHPpC': '0.821',
 'pbcHTcdtC': '0.735',
 'pbcHTcdtScaled': '0.072',
 'pbcHTcdtScaledCI': '$-$0.018 to 0.139',
 'pbcKmFour': '0.756537',
 'pbcKmFourComp': '0.724359',
 'pbcKmMaxDiff': '$2.2\\times10^{-16}$',
 'pbcLogitAccR': '0.863',
 'pbcN': '312',
 'pbcOldFour': '0.754662',
 'pbcOldFourComp': '0.724109',
 'pbcResolved': '290',
 'pbcRetroAccR': '0.833',
 'pbcRetroPathTimelyR': '0.481',
 'pbcRetroTimelyR': '0.193',
 'pbcTcdtAccR': '0.793',
 'pbcTcdtAct': '0.616',
 'pbcTcdtTimelyR': '0.666',
 'pbcTptAccR': '0.810',
 'pbcTptPathTimelyR': '0.383',
 'pbcTptTimelyR': '0.173',
 'pbcUnresolved': '22',
 'pbcVisits': '1\\,945',
 'synFiltAcc': '0.686',
 'synFiltRulesExp': '9.2',
 'synForestAcc': '0.686',
 'synHCapDAcc': '+0.030',
 'synHCapDAccCI': '$-$0.002 to 0.071',
 'synHDriverRecovered': '98',
 'synHExitDAcc': '+0.034',
 'synHFiltDriverShare': '65',
 'synHLargeDAcc': '+0.058',
 'synHMainBetter': '98',
 'synHMainDAcc': '+0.046',
 'synHMainDAccCI': '0.004 to 0.092',
 'synHMainDTimely': '+0.144',
 'synHMainDTimelyCI': '0.029 to 0.271',
 'synHMainRulesFiltExp': '92',
 'synHMainRulesTcdt': '17',
 'synHRareDAcc': '+0.006',
 'synHShiftDAcc': '+0.037',
 'synHSixDAcc': '+0.042',
 'synHSmallDAcc': '+0.032',
 'synLandAcc': '0.688',
 'synLandRulesExp': '11.9',
 'synLogitAcc': '0.694',
 'synNullReps': '400',
 'synNullSplitCI': '4.1\\% to 8.8\\%',
 'synNullSplitPct': '6.0',
 'synNullSplitReps': '24',
 'synPCapDAcc': '$-$0.003',
 'synPCapDAccCI': '$-$0.048 to 0.044',
 'synPMainDAcc': '$-$0.007',
 'synPMainRulesFiltExp': '29',
 'synPMainRulesTcdt': '16',
 'synPSixDAcc': '$-$0.018',
 'synPSixRareDTimely': '$-$0.199',
 'synPSmallDAcc': '$-$0.019',
 'synRetroAcc': '0.912',
 'synRetroPathAcc': '0.501',
 'synRetroTimely': '0.076',
 'synStartLarge': '100\\%, 100\\%, 95\\% and 93\\%',
 'synSurvAcc': '0.689',
 'synTcdtAcc': '0.685',
 'synTcdtRules': '7.8',
 'synTptAcc': '0.912',
 'synTptPathAcc': '0.500',
 'synTptTimely': '0.077',
 'synUnavailPct': '41',
 'upCapLandPrec': '0.903',
 'upCapLandRate': '0.459',
 'upCapLandTimely': '0.709',
 'upCapTcdtPrec': '0.920',
 'upCapTcdtRate': '0.370',
 'upCapTcdtTimely': '0.582',
 'upCellHighHaz': '0.593',
 'upCellHighN': '54',
 'upCellLowHaz': '0.020',
 'upCellLowN': '688',
 'upDropAny': '403',
 'upEvDev': '282',
 'upEventRatePct': '49',
 'upEvents': '385',
 'upExclNoCourse': '21',
 'upExclRepeat': '169',
 'upFAR': '34',
 'upFARStill': '20',
 'upFARStillC': '14',
 'upHBDKm': '$-$0.037',
 'upHBDKmCI': '$-$0.053 to $-$0.021',
 'upHBKm': '0.148',
 'upHBLogit': '0.111',
 'upHBPp': '0.108',
 'upHBTcdt': '0.111',
 'upHObs': '0.172',
 'upHPredLogit': '0.105',
 'upHPredPp': '0.125',
 'upLeaveFirstFourPct': '78',
 'upN': '782',
 'upNdev': '586',
 'upPassive': '166',
 'upRDLandAcc': '$-$0.030',
 'upRDLandAccCI': '$-$0.081 to 0.022',
 'upRDLandPrec': '$-$0.077',
 'upRDLandPrecCI': '$-$0.135 to $-$0.024',
 'upRDLandTimely': '+0.063',
 'upRDLandTimelyCI': '0.014 to 0.123',
 'upREvents': '79',
 'upRForestAcc': '0.844',
 'upRForestPrec': '0.903',
 'upRLandRate': '0.563',
 'upRN': '135',
 'upRRetroAcc': '0.807',
 'upRRetroPathAcc': '0.415',
 'upRRetroTimely': '0.101',
 'upRRules': '9/8/8',
 'upRSplits': '8/7/7',
 'upRTcdtAcc': '0.785',
 'upRTcdtAccCI': '0.719 to 0.852',
 'upRTcdtPrec': '0.778',
 'upRTcdtRate': '0.667',
 'upRTcdtTimely': '0.886',
 'upRTptAcc': '0.859',
 'upRTptPathAcc': '0.459',
 'upRecords': '974',
 'upRootChemPcts': '51\\%, 37\\%, 44\\%',
 'upSLandAcc': '0.721',
 'upSTcdtAcc': '0.705',
 'upStillC': '28',
 'upTwoCells': '8',
 'upTwoFlag': '3',
 'upTwoFlagAN': '154',
 'upTwoFlagAPct': '85',
 'upTwoFlagBN': '94',
 'upTwoFlagBPct': '50',
 'upTwoFlagCN': '10',
 'upTwoN': '522',
 'upTwoRelevant': '4',
 'upTwoSplits': '7',
 'upUnresolvedEvents': '46',
 'upUnresolvedLabels': '166',
 'upYAlarms': '124',
 'upYLaterFalse': '9',
 'upYLaterTrue': '6',
 'upYOldAlarms': '119',
 'upYOldLaterFalse': '1',
 'upYOldLaterTrue': '5',
 'upYOldOne': '113',
 'upYOne': '109'}

MANUSCRIPT_TABLES = {'tbl:diff': {'columns': ['Accuracy', 'Timely sensitivity'],
              'rows': [(('Filtered cascade', 'Synthetic process'),
                        ['$-$0.002 ($-$0.018 to 0.005)', '$-$0.009 ($-$0.094 to 0.065)']),
                       (('Filtered cascade', 'Student dropout'),
                        ['$-$0.007 ($-$0.067 to 0.052)', '+0.063 (0.014 to 0.123)']),
                       (('Filtered cascade', 'OULAD'),
                        ['$-$0.020 ($-$0.028 to $-$0.012)', '+0.093 (0.082 to 0.105)']),
                       (('Filtered cascade', 'PBC'),
                        ['$-$0.012 ($-$0.041 to 0.014)', '$-$0.038 ($-$0.134 to 0.023)']),
                       (('Landmark cascade', 'Synthetic process'),
                        ['$-$0.003 ($-$0.027 to 0.009)', '$-$0.028 ($-$0.124 to 0.050)']),
                       (('Landmark cascade', 'Student dropout'),
                        ['$-$0.030 ($-$0.081 to 0.022)', '+0.063 (0.014 to 0.123)']),
                       (('Landmark cascade', 'OULAD'),
                        ['+0.018 (0.011 to 0.025)', '$-$0.029 ($-$0.038 to $-$0.020)']),
                       (('Landmark cascade', 'PBC'), ['+0.006 ($-$0.023 to 0.041)', '$-$0.057 ($-$0.154 to 0.009)']),
                       (('Landmark survival trees', 'Synthetic process'),
                        ['$-$0.004 ($-$0.037 to 0.030)', '$-$0.029 ($-$0.126 to 0.056)']),
                       (('Landmark survival trees', 'Student dropout'),
                        ['+0.000 ($-$0.074 to 0.067)', '+0.101 (0.025 to 0.185)']),
                       (('Landmark survival trees', 'OULAD'),
                        ['+0.039 (0.031 to 0.047)', '$-$0.076 ($-$0.086 to $-$0.065)']),
                       (('Landmark survival trees', 'PBC'),
                        ['+0.012 ($-$0.023 to 0.051)', '$-$0.117 ($-$0.191 to $-$0.057)']),
                       (('Logistic cascade', 'Synthetic process'),
                        ['$-$0.009 ($-$0.037 to 0.018)', '+0.018 ($-$0.074 to 0.103)']),
                       (('Logistic cascade', 'Student dropout'),
                        ['+0.007 ($-$0.052 to 0.067)', '$-$0.025 ($-$0.073 to 0.024)']),
                       (('Logistic cascade', 'OULAD'),
                        ['$-$0.079 ($-$0.087 to $-$0.070)', '+0.021 (0.008 to 0.033)']),
                       (('Logistic cascade', 'PBC'),
                        ['$-$0.071 ($-$0.105 to $-$0.032)', '$-$0.169 ($-$0.256 to $-$0.102)']),
                       (('Forest cascade', 'Synthetic process'),
                        ['$-$0.001 ($-$0.029 to 0.026)', '+0.026 ($-$0.081 to 0.117)']),
                       (('Forest cascade', 'Student dropout'),
                        ['$-$0.059 ($-$0.119 to 0.000)', '+0.063 (0.014 to 0.125)']),
                       (('Forest cascade', 'OULAD'),
                        ['$-$0.051 ($-$0.059 to $-$0.043)', '$-$0.015 ($-$0.026 to $-$0.004)']),
                       (('Forest cascade', 'PBC'),
                        ['$-$0.059 ($-$0.096 to $-$0.007)', '$-$0.112 ($-$0.199 to $-$0.048)'])]},
 'tbl:hazard': {'columns': ['Brier', 'Skill', 'C', 'Brier', 'Brier'],
                'rows': [('Life table (no split)', ['0.0626', '0', '0.500', '0.04680', '0.148']),
                         ('TCDT, hazard mode', ['0.0581', '0.072 ($-$0.018 to 0.139)', '0.735', '0.04602', '0.111']),
                         ('Person-period tree', ['0.0550', '0.121 (0.070 to 0.178)', '0.821', '0.04596', '0.108']),
                         ('Logistic hazard model',
                          ['0.0483', '0.228 (0.174 to 0.265)', '0.870', '0.04575', '0.111'])]},
 'tbl:public': {'columns': ['Accuracy', 'Sens.', 'Timely', 'Act.', 'Prec.', 'Alarms', 'Rules'],
                'rows': [(('OULAD, hold-out presentation', 'TCDT'),
                          ['0.662 (0.652--0.671)', '0.789', '0.789', '0.746', '0.560', '0.573', '37']),
                         (('OULAD, hold-out presentation', 'Landmark cascade'),
                          ['0.644 (0.634--0.653)', '0.818', '0.818', '0.774', '0.542', '0.615', '31']),
                         (('OULAD, hold-out presentation', 'Filtered cascade'),
                          ['0.682 (0.671--0.691)', '0.695', '0.695', '0.660', '0.593', '0.478', '85']),
                         (('OULAD, hold-out presentation', 'Landmark survival trees'),
                          ['0.622 (0.612--0.633)', '0.864', '0.864', '0.818', '0.522', '0.674', '--']),
                         (('OULAD, hold-out presentation', 'Logistic cascade'),
                          ['0.741 (0.732--0.750)', '0.767', '0.767', '0.723', '0.655', '0.477', '--']),
                         (('OULAD, hold-out presentation', 'Forest cascade'),
                          ['0.712 (0.703--0.721)', '0.804', '0.804', '0.757', '0.612', '0.535', '--']),
                         (('OULAD, hold-out presentation', 'First-stage tree'),
                          ['0.637 (0.627--0.647)', '0.458', '0.458', '0.436', '0.567', '0.329', '4']),
                         (('OULAD, hold-out presentation', 'Unconstrained tree, online'),
                          ['0.715 (0.706--0.724)', '0.415', '0.415', '0.408', '0.782', '0.216', '--']),
                         (('OULAD, hold-out presentation', 'Time-penalised tree, online'),
                          ['0.720 (0.712--0.729)', '0.417', '0.417', '0.409', '0.799', '0.212', '--']),
                         (('OULAD, hold-out presentation', 'Unconstrained tree, end of window'),
                          ['0.869 (0.862--0.876)', '0.795', '0.415', '0.408', '0.873', '0.371', '--']),
                         (('OULAD, hold-out presentation', 'Time-penalised tree, end of window'),
                          ['0.875 (0.868--0.881)', '0.797', '0.417', '0.409', '0.884', '0.367', '--']),
                         (('PBC, repeated cross-validation', 'TCDT'),
                          ['0.793 (0.762--0.830)', '0.666', '0.666', '0.616', '0.658', '0.308', '6.0']),
                         (('PBC, repeated cross-validation', 'Landmark cascade'),
                          ['0.786 (0.759--0.806)', '0.723', '0.723', '0.676', '0.629', '0.349', '36.0']),
                         (('PBC, repeated cross-validation', 'Filtered cascade'),
                          ['0.804 (0.771--0.834)', '0.704', '0.704', '0.657', '0.669', '0.320', '19.6']),
                         (('PBC, repeated cross-validation', 'Landmark survival trees'),
                          ['0.780 (0.756--0.807)', '0.782', '0.782', '0.737', '0.608', '0.391', '--']),
                         (('PBC, repeated cross-validation', 'Logistic cascade'),
                          ['0.863 (0.842--0.879)', '0.835', '0.835', '0.790', '0.745', '0.340', '--']),
                         (('PBC, repeated cross-validation', 'Forest cascade'),
                          ['0.851 (0.830--0.869)', '0.778', '0.778', '0.733', '0.744', '0.317', '--']),
                         (('PBC, repeated cross-validation', 'First-stage tree'),
                          ['0.789 (0.763--0.816)', '0.537', '0.537', '0.491', '0.703', '0.233', '3.8']),
                         (('PBC, repeated cross-validation', 'Unconstrained tree, online'),
                          ['0.758 (0.717--0.788)', '0.481', '0.481', '0.467', '0.632', '0.231', '--']),
                         (('PBC, repeated cross-validation', 'Time-penalised tree, online'),
                          ['0.721 (0.671--0.783)', '0.383', '0.383', '0.352', '0.551', '0.209', '--']),
                         (('PBC, repeated cross-validation', 'Unconstrained tree, end of window'),
                          ['0.833 (0.798--0.861)', '0.729', '0.193', '0.159', '0.723', '0.306', '--']),
                         (('PBC, repeated cross-validation', 'Time-penalised tree, end of window'),
                          ['0.810 (0.780--0.843)', '0.678', '0.173', '0.143', '0.692', '0.298', '--'])]},
 'tbl:synthetic': {'columns': ['Accuracy', 'Sens.', 'Spec.', 'Timely', 'Ahead', 'Splits', 'Rules', 'Tests'],
                   'rows': [('TCDT',
                             ['0.685 (0.017)', '0.780', '0.589', '0.780 (0.055)', '0.287', '6.8', '7.8', '3.3']),
                            ('Landmark cascade',
                             ['0.688 (0.018)', '0.809', '0.567', '0.809 (0.039)', '0.290', '6.8', '11.9', '3.7']),
                            ('Filtered cascade',
                             ['0.686 (0.018)', '0.789', '0.584', '0.789 (0.053)', '0.288', '5.8', '9.2', '3.4']),
                            ('Landmark survival trees',
                             ['0.689 (0.019)', '0.810', '0.568', '0.810 (0.037)', '0.289', '13.7', '--', '--']),
                            ('Logistic cascade',
                             ['0.694 (0.013)', '0.762', '0.625', '0.762 (0.036)', '0.274', '--', '--', '--']),
                            ('Forest cascade',
                             ['0.686 (0.014)', '0.754', '0.617', '0.754 (0.040)', '0.288', '--', '--', '--']),
                            ('First-stage tree',
                             ['0.634 (0.009)', '0.513', '0.756', '0.513 (0.079)', '0.234', '2.1', '3.1', '1.7']),
                            ('Unconstrained tree, online',
                             ['0.501 (0.009)', '0.076', '0.926', '0.076 (0.049)', '0.000', '4.6', '5.6', '--']),
                            ('Time-penalised tree, online',
                             ['0.500 (0.009)', '0.077', '0.924', '0.077 (0.036)', '0.000', '14.7', '15.7', '--']),
                            ('Unconstrained tree, end of window',
                             ['0.912 (0.006)', '0.898', '0.926', '0.076 (0.049)', '0.000', '4.6', '5.6', '2.5']),
                            ('Time-penalised tree, end of window',
                             ['0.912 (0.005)', '0.899', '0.924', '0.077 (0.036)', '0.000', '14.7', '15.7', '--'])]},
 'tbl:up': {'columns': ['Accuracy', 'Sens.', 'Timely', 'Prec.', 'Alarms', 't$_1$/all'],
            'rows': [(('Rolling training, cohorts 2017--2018', 'TCDT'),
                      ['0.785 (0.719--0.852)', '0.886', '0.886', '0.778', '0.667', '76/90']),
                     (('Rolling training, cohorts 2017--2018', 'Landmark cascade'),
                      ['0.815 (0.748--0.874)', '0.823', '0.823', '0.855', '0.563', '76/76']),
                     (('Rolling training, cohorts 2017--2018', 'Filtered cascade'),
                      ['0.793 (0.726--0.859)', '0.823', '0.823', '0.823', '0.585', '76/79']),
                     (('Rolling training, cohorts 2017--2018', 'Landmark survival trees'),
                      ['0.785 (0.719--0.852)', '0.785', '0.785', '0.838', '0.548', '55/74']),
                     (('Rolling training, cohorts 2017--2018', 'Logistic cascade'),
                      ['0.778 (0.704--0.844)', '0.911', '0.911', '0.758', '0.704', '92/95']),
                     (('Rolling training, cohorts 2017--2018', 'Forest cascade'),
                      ['0.844 (0.778--0.904)', '0.823', '0.823', '0.903', '0.533', '65/72']),
                     (('Rolling training, cohorts 2017--2018', 'First-stage tree'),
                      ['0.815 (0.748--0.874)', '0.823', '0.823', '0.855', '0.563', '76/76']),
                     (('Rolling training, cohorts 2017--2018', 'Unconstrained tree, online'),
                      ['0.415 (0.333--0.496)', '0.101', '0.101', '0.500', '0.119', '0/16']),
                     (('Rolling training, cohorts 2017--2018', 'Time-penalised tree, online'),
                      ['0.459 (0.370--0.541)', '0.101', '0.101', '0.800', '0.074', '0/10']),
                     (('Rolling training, cohorts 2017--2018', 'Unconstrained tree, end of window'),
                      ['0.807 (0.741--0.874)', '0.772', '0.101', '0.884', '0.511', '0/69']),
                     (('Rolling training, cohorts 2017--2018', 'Time-penalised tree, end of window'),
                      ['0.859 (0.800--0.911)', '0.785', '0.101', '0.969', '0.474', '0/64']),
                     (('Rolling training, cohort 2019', 'TCDT'),
                      ['0.705 (0.590--0.820)', '0.833', '0.833', '0.588', '0.557', '33/34']),
                     (('Rolling training, cohort 2019', 'Landmark cascade'),
                      ['0.721 (0.607--0.836)', '0.875', '0.875', '0.600', '0.574', '33/35']),
                     (('Rolling training, cohort 2019', 'Filtered cascade'),
                      ['0.721 (0.607--0.836)', '0.875', '0.875', '0.600', '0.574', '33/35']),
                     (('Retrospective split, cohorts 2017--2019', 'TCDT'),
                      ['0.765 (0.704--0.821)', '0.854', '0.854', '0.739', '0.607', '113/119']),
                     (('Retrospective split, cohorts 2017--2019', 'Landmark cascade'),
                      ['0.745 (0.679--0.806)', '0.825', '0.825', '0.726', '0.597', '113/117']),
                     (('Retrospective split, cohorts 2017--2019', 'Filtered cascade'),
                      ['0.755 (0.694--0.811)', '0.845', '0.845', '0.731', '0.607', '113/119'])]},
 'tbl:updata': {'columns': ['$t_1$', '$t_2$', '$t_3$', '$t_4$'],
                'rows': [('Students at risk, all cohorts', ['782', '728', '633', '548']),
                         ('entry cohorts 2010--2016', ['586', '554', '489', '417']),
                         ('test cohorts 2017--2018', ['135', '117', '91', '81']),
                         ('test cohort 2019', ['61', '57', '53', '50']),
                         ('Events among the students at risk', ['385', '334', '239', '156']),
                         ('Departures without a degree right after the semester', ['51', '95', '83', '87']),
                         ('Degree recorded right after the semester', ['3', '0', '2', '1']),
                         ('State variables (courses)', ['9', '20', '29', '40'])]}}


# ------------------------------------------------------------------------------------------------------------
# tables of this run, in the layout of the manuscript tables
# ------------------------------------------------------------------------------------------------------------
def run_tables(res):
    out = {}
    def put(lab, fn):
        try:
            out[lab] = fn()
        except Exception as e:                    # e.g. private data not supplied
            out[lab] = e
    put("tbl:synthetic", lambda: PT.synthetic_table(res["synthetic"]))
    put("tbl:up", lambda: PT.up_table(res["up"]))
    put("tbl:public", lambda: PT.public_table(res))
    put("tbl:hazard", lambda: PT.hazard_table(res))
    put("tbl:diff", lambda: PT.diff_table(res))
    put("tbl:updata", lambda: pd.read_csv(os.path.join(res["up"], "up_r3_risk_sets.csv"), index_col=0, dtype=str))
    return out


def _lookup(tab, key, j, cols):
    """cell j of the row 'key' of a table of this run (row keys may be (group, label) tuples)."""
    idx = list(tab.index)
    if isinstance(key, tuple) and key not in idx:
        cand = [i for i in idx if isinstance(i, tuple) and i[1] == key[1] and str(key[0]).startswith(str(i[0])[:20])]
        key = cand[0] if cand else key
    if key not in idx:
        return None
    r = tab.iloc[idx.index(key)]
    return str(r.iloc[j]) if j < len(r) else None


def check(res, tpt_status=None):
    """Compare every macro and table cell of the manuscript with this run."""
    rd = R(res)
    rows = []
    tpt_note = {k: v for k, v in (tpt_status or {}).items()}
    for name, (fn, how, src) in specs().items():
        ms = MANUSCRIPT_MACROS.get(name, MANUSCRIPT_TEXT.get(name))
        try:
            v = fn(rd)
            got = v if how == "raw" else fmt(v, how)
            st = "match" if norm(got) == norm(ms) else "differ"
        except Exception as e:
            got, st = f"({type(e).__name__}: {str(e)[:60]})", "not computed"
        base = name.replace("text:", "")
        ds = base[:2] if base[:2] in ("ou", "up") else base[:3]
        ds = {"syn": "synthetic", "ou": "oulad", "pbc": "pbc", "up": "up"}[ds]
        note = ""
        if ("Tpt" in name) and ds in tpt_note and not str(tpt_note[ds]).startswith("executed"):
            note = "TpT " + str(tpt_note[ds])
        if src.startswith("r2/") or "(oulad_analysis.py)" in src or "(up_analysis.py)" in src:
            note = (note + "; " if note else "") + "earlier-round module, rerun in this notebook"
        rows.append({"kind": "text" if name.startswith("text:") else "macro", "item": name, "manuscript": ms, "this run": got,
                     "status": st, "source": src, "note": note})
    for name, why in NOT_RECOMPUTABLE.items():
        rows.append({"kind": "macro", "item": name, "manuscript": MANUSCRIPT_MACROS.get(name), "this run": "", "status": "not computed",
                     "source": "", "note": why})
    missing = sorted(set(MANUSCRIPT_MACROS) - set(specs()) - set(NOT_RECOMPUTABLE))
    for name in missing:
        rows.append({"kind": "macro", "item": name, "manuscript": MANUSCRIPT_MACROS[name], "this run": "", "status": "not computed",
                     "source": "", "note": "no specification"})
    tabs = run_tables(res)
    for lab, spec in MANUSCRIPT_TABLES.items():
        tab = tabs.get(lab)
        for key, cells in spec["rows"]:
            for j, (col, ms) in enumerate(zip(spec["columns"], cells)):
                item = f"{lab} | {' / '.join(key) if isinstance(key, tuple) else key} | {col}"
                if isinstance(tab, Exception) or tab is None:
                    got, st = f"({type(tab).__name__})", "not computed"
                else:
                    got = _lookup(tab, key, j, spec["columns"])
                    st = "not computed" if got is None or got == "nan" else ("match" if norm(got) == norm(ms) else "differ")
                note = ""
                if "Time-penalised" in item and not all(str(v).startswith("executed") for v in tpt_note.values()) and tpt_note:
                    note = "TpT: " + "; ".join(f"{k} {v}" for k, v in tpt_note.items() if not str(v).startswith("executed"))
                rows.append({"kind": "table cell", "item": item, "manuscript": ms, "this run": got, "status": st, "source": lab, "note": note})
    return pd.DataFrame(rows)
