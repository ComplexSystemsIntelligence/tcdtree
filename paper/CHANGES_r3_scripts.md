# Changes made to the round-3 analysis scripts when they were assembled into this package

The analyses of the four round-3 scripts are unchanged; only paths, optional inputs and repetition counts were
made configurable (defaults = the paper's settings), the Agg backend is skipped inside a notebook, and
`synthetic_r3_extra.py` was wrapped in `main()` and writes next to the other synthetic results.
`tcdt.py` is the latest version (fallback hazard for cells without subtree; 'uncovered' counts only open DEFER cells).

| file | original line | replaced by |
|---|---|---|
| `synthetic_r3.py` | `CODE = os.environ.get("TCDT_CODE", os.path.join(HERE, "..", "r3", "TCDT_code"))` | `CODE = os.environ.get("TCDT_CODE", HERE)` |
| `synthetic_r3.py` | `OUT = HERE` | `OUT = os.environ.get("SYNTH_OUT", os.path.join(HERE, "results_r3", "synthetic"))` |
| `synthetic_r3.py` | `REPS, N_TEST, N_TRAIN = 100, 3000, 1000` | `REPS, N_TEST, N_TRAIN = int(os.environ.get("SYNTH_R3_REPS", "100")), 3000, 1000` |
| `synthetic_r3.py` | `old = pd.read_csv(os.environ.get("OLD_SYNTH", os.path.join(HERE, "..", "r3", "TCDT_results` | `old_file = os.environ.get("OLD_SYNTH", os.path.join(REF, "r2", "synthetic_policies.csv"))` |
| `synthetic_r3.py` | `mpl.use("Agg")` | `if "IPython" not in sys.modules:` |
| `oulad_r3.py` | `CODE = Path(os.environ.get("OULAD_CODE", HERE / "TCDT_code"))` | `CODE = Path(os.environ.get("OULAD_CODE", HERE))` |
| `oulad_r3.py` | `OUT = Path(os.environ.get("R3_OUT", HERE / "results_r3"))` | `OUT = Path(os.environ.get("R3_OUT", HERE / "results_r3" / "oulad"))` |
| `oulad_r3.py` | `old = pd.read_csv(CODE.parent / "TCDT_results" / "oulad_holdout_metrics.csv", index_col=0)` | `main = next(o for o in out if o[0]["analysis"] == "information" and o[0]["variant"] == "fu` |
| `oulad_r3.py` | `reproduction block of holdout()` | `runs only if reference/r2/oulad_holdout_metrics.csv exists` |
| `oulad_r3.py` | `old = pd.read_csv(CODE.parent / "TCDT_results" / "oulad_cv_metrics.csv")` | `old_file = REF / "r2" / "oulad_cv_metrics.csv"` |
| `oulad_r3.py` | `N_BOOT, BOOT_SEED = 1000, 20261121` | `N_BOOT, BOOT_SEED = int(os.environ.get("OULAD_R3_BOOT", "1000")), 20261121` |
| `oulad_r3.py` | `GCV_FOLDS, GCV_REPEATS, GCV_SEED = 5, 5, 1` | `GCV_FOLDS, GCV_REPEATS, GCV_SEED = 5, int(os.environ.get("OULAD_R3_GCV_REPEATS", "5")), 1` |
| `pbc_r3.py` | `os.environ.get("PBC_OLD", os.path.join(HERE, "..", "in", "TCDT_results", "pbc_cv_repeats.c` | `PBC_OLD` |
| `pbc_r3.py` | `new = pd.read_csv(out("pbc_r3_warning_cv_repeats_H5.csv"))` | `new = pd.read_csv(out("pbc_r3_warning_cv_repeats_H5.csv"))` |
| `pbc_r3.py` | `OUT = os.environ.get("PBC_OUT", os.path.join(HERE, "results_r3"))` | `OUT = os.environ.get("PBC_OUT", os.path.join(HERE, "results_r3", "pbc"))` |
| `pbc_r3.py` | `old = old[old.model.isin(OLD_MODELS)]` | `old = old[old.model.isin(OLD_MODELS)]` |
| `pbc_r3_note.py` | `D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_r3")` | `D = os.environ.get("PBC_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "re` |
| `up_r3.py` | `OUT = os.environ.get("UP_OUT", "results_r3"); DATA = os.environ.get("UP_DATA", "up_data")` | `OUT = os.environ.get("UP_OUT", os.path.join("results_r3", "up")); DATA = os.environ.get("U` |
| `up_r3.py` | `OLD = os.environ.get("UP_OLD", "../TCDT_results")` | `OLD = os.environ.get("UP_OLD", os.path.join(os.environ.get("TCDT_REF", os.path.join(HERE, ` |
| `up_r3.py` | `tpt = pd.read_csv(f"{OUT}/up_r3_tpt_metrics.csv")` | `def tpt_pred(d, c, m):` |
| `up_r3.py` | `old = pd.read_csv(f"{OLD}/up_holdout_metrics.csv").set_index("model")` | `if not os.path.exists(f"{OLD}/up_holdout_metrics.csv"):` |
| `up_r3.py` | `B_BOOT, B_STAB = 2000, 200` | `B_BOOT, B_STAB = int(os.environ.get("UP_R3_BOOT", "2000")), int(os.environ.get("UP_R3_STAB` |
| `up_r3_tpt.py` | `OUT = os.environ.get("UP_OUT", "results_r3")` | `OUT = os.environ.get("UP_OUT", os.path.join("results_r3", "up"))` |
| `up_r3_figures.py` | `import os` | `import os, sys` |
| `up_r3_figures.py` | `matplotlib.use("Agg")` | `if "IPython" not in sys.modules:` |
| `up_r3_figures.py` | `OUT = os.environ.get("UP_OUT", "results_r3")` | `OUT = os.environ.get("UP_OUT", os.path.join("results_r3", "up"))` |
| `synthetic_r3_extra.py` | `if __name__ == "__main__":` | `def main():` |
| `synthetic_r3_extra.py` | `f"{HERE}/` | `f"{S.OUT}/` |
| `synthetic_r3_extra.py` | `print("done", time.time() - t0)` | `S.BASE = base_saved                     # restore the generator defaults of synthetic_r3` |
