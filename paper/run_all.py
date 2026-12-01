"""run_all.py -- recompute the paper on the public data with the tcdtree package.

Runs the analysis scripts of this folder in the order of the reproduction notebook of the paper
and compares every reported number with the manuscript (paper_numbers_r3.check).

Usage:  python run_all.py [synthetic] [oulad] [pbc] [up] [--steps a,b,c]
        (default: synthetic oulad pbc; 'up' needs the private tables in up_data/)

Environment: TCDT_JOBS (worker processes, default: all cores), SKLONG_PYTHON (a Python 3.10 interpreter
with scikit-longitudinal 0.1.10 for the time-penalised tree; without it the paper's TpT result files in
reference/tpt_r3 are used), UP_DATA (folder of the private student tables).  Results go to results_r3/.
The paper settings are the defaults (100 synthetic replicates, 1000 bootstrap resamples on OULAD,
50 repeats of five-fold cross-validation on PBC, ...).
"""
import glob
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
N_JOBS = int(os.environ.get("TCDT_JOBS", os.cpu_count() or 1))
RES = {d: os.path.join(HERE, "results_r3", d) for d in ("synthetic", "oulad", "pbc", "up")}
for d in RES.values():
    os.makedirs(d, exist_ok=True)
UP_DATA = os.path.abspath(os.environ.get("UP_DATA", os.path.join(HERE, "up_data")))
SKLONG = os.environ.get("SKLONG_PYTHON", "")
os.environ.update({
    "TCDT_CODE": HERE, "OULAD_CODE": HERE, "TCDT_REF": os.path.join(HERE, "reference"),
    "PYTHONPATH": os.pathsep.join([HERE] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]),
    "SYNTH_OUT": RES["synthetic"], "SYNTH_JOBS": str(N_JOBS), "SYNTH_REPS": "100", "SYNTH_R3_REPS": "100",
    "OLD_SYNTH": os.path.join(RES["synthetic"], "synthetic_policies.csv"),
    "R3_OUT": RES["oulad"], "R3_JOBS": str(N_JOBS), "OULAD_DATA": os.path.join(HERE, "oulad_data"),
    "OULAD_OUT": os.path.join(RES["oulad"], "r2"), "OULAD_JOBS": str(N_JOBS), "OULAD_CV_REPEATS": "5",
    "OULAD_R3_BOOT": "1000", "OULAD_R3_GCV_REPEATS": "5",
    "PBC_OUT": RES["pbc"], "PBC_JOBS": str(N_JOBS), "PBC_REPEATS": "50", "PBC_CAP_REPEATS": "10",
    "UP_OUT": RES["up"], "UP_DATA": UP_DATA, "UP_PRIVATE": os.path.join(HERE, "up_private_tmp"),
    "UP_JOBS": str(N_JOBS), "UP_R3_BOOT": "2000", "UP_R3_STAB": "200"})
TPT_STATUS = {}


def timed(label, fn, *a, **kw):
    t0 = time.time()
    out = fn(*a, **kw)
    print(f"[{label}] {time.time() - t0:.0f} s", flush=True)
    return out


def tpt_step(dataset, args):
    """Run a TpT step in the scikit-longitudinal interpreter, or load the paper's TpT result files."""
    if SKLONG and os.path.exists(SKLONG):
        r = subprocess.run([SKLONG] + args, cwd=HERE, env=os.environ.copy(), capture_output=True, text=True)
        print(r.stdout[-2000:])
        if r.returncode:
            print(r.stderr[-3000:])
            raise RuntimeError(f"TpT step {args} failed")
        TPT_STATUS[dataset] = "executed"
    else:
        src = os.path.join(HERE, "reference", "tpt_r3", dataset)
        for f in glob.glob(os.path.join(src, "*")):
            shutil.copy(f, RES[dataset])
        TPT_STATUS[dataset] = "loaded from reference/tpt_r3 (not executed here)"
    print(f"TpT, {dataset}: {TPT_STATUS[dataset]}")


def oulad_archive():
    """The OULAD scripts read oulad_data/oulad.zip; reuse the archive cached by tcdtree if there is one."""
    target = os.path.join(HERE, "oulad_data", "oulad.zip")
    if not os.path.exists(target):
        from tcdtree.datasets.oulad import OULAD_SHA256, OULAD_URL
        from tcdtree.datasets import fetch
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copy(fetch(OULAD_URL, "oulad_uci349.zip", OULAD_SHA256), target)


def synthetic():
    import synthetic_study as SS
    import synthetic_r3 as S3
    import synthetic_r3_extra as SX
    timed("synthetic_study", SS.main, reps=100, n_jobs=N_JOBS)
    for part in ("design", "pilot", "key"):
        timed(f"synthetic_r3 {part}", getattr(S3, part))
    tpt_step("synthetic", ["synthetic_r3.py", "tpt"])
    for part in ("hp", "capacity", "capacity40", "summary", "figure"):
        timed(f"synthetic_r3 {part}", getattr(S3, part))
    timed("synthetic_r3_extra", SX.main)


def oulad():
    oulad_archive()
    import matplotlib.pyplot as plt
    import oulad_analysis as OA
    import oulad_r3 as O
    O.OUT.mkdir(parents=True, exist_ok=True)
    for step in ("build", "holdout", "endpoints_prev", "gcv", "hazard", "calendar"):
        timed(f"oulad_r3 {step}", getattr(O, step))
    timed("oulad_analysis (earlier round)", OA.main)
    plt.close("all")
    for step in ("capacity", "capacity_extend", "operating", "operating_summary"):
        timed(f"oulad_r3 {step}", getattr(O, step))
    tpt_step("oulad", ["oulad_r3.py", "tpt"])
    timed("oulad_r3 report", O.report)
    plt.close("all")


def pbc():
    import pandas as pd
    import pbc_r3 as PB
    for step in ("run_hazard", "run_hazard_cv", "run_warning_cv", "check_old_policies", "export_tpt"):
        timed(f"pbc_r3 {step}", getattr(PB, step))
    P = PB._pbc()
    df = P.load_data()
    b = P.baseline(df)
    yw, unres = P.warning_target(b, PB.H_DAYS[5])
    pd.DataFrame({"quantity": ["patients", "visits", "resolved_5y", "unresolved_5y", "deaths_5y"],
                  "value": [df["id"].nunique(), len(df), len(yw), len(unres), int(yw.sum())]}).to_csv(
        os.path.join(RES["pbc"], "pbc_r3_population.csv"), index=False)
    tpt_step("pbc", ["pbc_r3.py", "tpt"])
    for step in ("run_capacity", "run_summary"):
        timed(f"pbc_r3 {step}", getattr(PB, step))


def up():
    if not all(os.path.exists(os.path.join(UP_DATA, f)) for f in ("up_students.csv", "up_courses.csv", "up_subjects.csv")):
        print(f"private tables not found in {UP_DATA}: the student-dropout case is skipped")
        return
    import matplotlib.pyplot as plt
    import paper_tables_r3 as PT
    tpt_step("up", ["up_r3_tpt.py"])
    os.environ["UP_OUT"] = os.path.join(RES["up"], "r2")
    import up_analysis
    os.environ["UP_OUT"] = RES["up"]
    timed("up_analysis (earlier round)", up_analysis.main)
    import up_r3
    import up_r3_figures
    timed("up_r3", up_r3.main)
    up_r3_figures.main()
    plt.close("all")
    shutil.rmtree(os.environ["UP_PRIVATE"], ignore_errors=True)      # per-student predictions are not kept
    PT.up_main_table(RES["up"])


def check():
    import paper_numbers_r3 as PN
    import paper_tables_r3 as PT
    try:
        PT.fate_figure(RES, os.path.join(HERE, "results_r3", "fig_fate"))
    except Exception as e:                                          # needs all four data sets
        print("fate figure skipped:", type(e).__name__, e)
    chk = PN.check(RES, tpt_status=TPT_STATUS)
    path = os.path.join(HERE, "results_r3", "paper_number_check.csv")
    chk.to_csv(path, index=False)
    print(chk.status.value_counts().to_string())
    bad = chk[chk.status == "differ"]
    if len(bad):
        print(bad.to_string())
    print("check table:", path)


if __name__ == "__main__":
    import tcdtree
    print(f"tcdtree {tcdtree.__version__}; {N_JOBS} worker processes")
    parts = [a for a in sys.argv[1:] if not a.startswith("-")] or ["synthetic", "oulad", "pbc"]
    for p in parts:
        {"synthetic": synthetic, "oulad": oulad, "pbc": pbc, "up": up}[p]()
    check()
