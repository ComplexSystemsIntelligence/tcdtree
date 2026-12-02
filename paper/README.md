# Illustrative applications: analysis scripts of the article

L. Gadár, J. Abonyi: *Temporally consistent decision trees for early warning and hazard
estimation on shrinking risk sets.*

This folder holds the analysis scripts of the paper. They were written against one module,
`tcdt`; the file `tcdt.py` here is a shim that exposes the same names from the installed
`tcdtree` package, so the scripts run unchanged and the results on the public data are computed by the
published package.

## Running

```bash
pip install tcdtree "numpy==2.0.2" "pandas==2.2.2" "scipy==1.14.1" "scikit-learn==1.6.1" "joblib==1.6.0" "matplotlib==3.10.0" pyarrow
bash run_all.sh                    # synthetic, OULAD and PBC; about 40 minutes on ten cores
bash run_all.sh pbc                # one part only
```

`run_all.py` follows the reproduction notebook of the paper and finishes with
`paper_numbers_r3.check`, which recomputes every number that the manuscript reports (the macros of
its preamble and the cells of its tables) and writes `results_r3/paper_number_check.csv`
(status *match*, *differ* or *not computed*). The OULAD archive is downloaded once from the UCI
Machine Learning Repository and verified by SHA-256; the PBC table is downloaded from the Rdatasets
mirror and verified by its fingerprint. The same run is available as the GitHub Actions workflow
*illustrative applications (full rerun)*.

The time-penalised tree (Valla 2024) needs scikit-longitudinal 0.1.10, which runs on Python 3.10
only. Point `SKLONG_PYTHON` to such an interpreter to rerun it; otherwise the paper's TpT result
files in `reference/tpt_r3` are used and reported as loaded.

The student-dropout case (University of Pannonia) uses pseudonymised institutional records that
cannot be made public. Its scripts (`up_*.py`) are included and run when the tables
`up_students.csv`, `up_courses.csv` and `up_subjects.csv` are placed in `up_data/`
(`bash run_all.sh up`); `reference/r2/up_holdout_metrics.csv` holds aggregate metrics only.

## Map of the paper

| Paper | Script and step | Result files |
|---|---|---|
| Synthetic key-task process (table, fate panel a, null splits) | `synthetic_study.py`, `synthetic_r3.py key` | `synthetic_policies.csv`, `synthetic_recovery.csv`, `synthetic_r3_key_*.csv` |
| Processes H and P (figure, text) | `synthetic_r3.py design pilot hp capacity capacity40 summary figure`, `synthetic_r3_extra.py` | `synthetic_r3_hp*.csv`, `fig_synthetic_paths.pdf` |
| Student dropout (tables, tree, capacity figure) | `up_case.py`, `up_analysis.py`, `up_r3.py`, `up_r3_tpt.py`, `up_r3_figures.py` | private data |
| OULAD (public table, robustness, hazard) | `oulad_r3.py build holdout endpoints_prev gcv hazard calendar capacity capacity_extend operating report`, `oulad_analysis.py` | `oulad_r3_*.csv`, `oulad_r3_fig_robustness.pdf` |
| PBC (public table, hazard figures, Kaplan–Meier identity) | `pbc_r3.py run_hazard run_hazard_cv run_warning_cv run_capacity run_summary` | `pbc_r3_*.csv`, `pbc_r3_fig_hazard*.pdf` |
| Fate figure, paired differences, all numbers | `paper_tables_r3.py`, `paper_numbers_r3.py` | `fig_fate.pdf`, `paper_number_check.csv` |
| Split test against `partykit::ctree` | `crosscheck/` (needs R) | `crosscheck/python_vs_partykit.csv` |

## Validation

* **partykit.** On 40 simulated data sets the split selection of the package chooses the same
  split variables with the same node and child sizes as `partykit::ctree` 1.2-29 in all 73 splits
  (`crosscheck/`; also part of the package's test suite).
* **The original module.** `tests/reference/tcdt_paper_r3.py` is the module with which the
  published results were computed. The test suite checks that the package makes the same decisions,
  policy by policy, on the synthetic processes, PBC and OULAD.
* **The published numbers.** In the original environment (macOS arm64, Python 3.12) the notebook
  run matched all 444 computable numbers of the manuscript (228 concern the private data). The run
  with the package on Linux x86_64 in the paper's package versions is recorded in
  `validation/paper_number_check_linux_x86_64.csv`: 424 numbers match; 17 differ in the third
  decimal, all of them results of the logistic and random-forest cascades or the logistic hazard
  model; the rest are the private student data and the capacity-matched comparisons, which were not
  rerun there. scikit-learn's random forests and logistic regressions can move single objects across
  the threshold between hardware platforms (floating-point rounding in tree building and BLAS);
  every conditional-inference result, and thus every TCDT number, is platform independent.

`CHANGES_r3_scripts.md` lists the changes made to the analysis scripts when they were assembled
(paths, optional inputs, repetition counts as parameters; no change to any analysis). The scripts
are otherwise those of the paper and are excluded from the package's style checks.
