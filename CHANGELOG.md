# Changelog

## 1.0 (2026-12-02) — first release

* The temporally consistent decision tree (`TCDT`) of Gadár and Abonyi: a single staged tree whose
  stages follow the decision times, grown by conditional inference inside each stage on the objects
  that earlier stages left undecided and that are still at risk; flag, defer and clear cells; online
  prediction, per-object explanations, rule listings, JSON persistence, matplotlib and TikZ drawings.
* Hazard mode for censored follow-up: log-rank split scores, Kaplan–Meier cell hazards, survival along
  paths; without splits it reproduces the Kaplan–Meier estimate at the decision times.
* Conditional-inference split selection identical to `partykit::ctree` on the 40 cross-check data sets
  (73 splits), part of the test suite.
* The evaluation protocol of the paper: timely and ahead sensitivity, calendar lead and actionable
  sensitivity, alarm workload, event fate, thresholds for a target workload chosen on training data,
  clustered bootstrap and paired differences, IPCW interval Brier score and concordance.
* Reference policies: landmark and filtered tree cascades, landmark survival trees, logistic and forest
  cascades, first-stage tree, unconstrained trees fitted on the retrospective table applied at the end
  of the window or online, and a wrapper of the time-penalised tree (scikit-longitudinal).
* `StagedData`: state tables of a shrinking risk set from lists of tables, wide tables or raw event logs.
* Data sets: the key-task and path-dependent (H, P) synthetic processes, the PBC sequential data
  (bundled, verified by fingerprint) and OULAD (downloaded once, verified by SHA-256).
* Illustrative applications of the article (synthetic processes, online learning, clinical follow-up,
  student dropout): `tcdtree reproduce` prints the main comparison tables next to the published
  values, and the `paper/` folder recomputes the results of the article on the public data.
* Interactive Streamlit dashboard (`tcdtree dashboard`), Sphinx documentation with an example gallery,
  and a Colab notebook.
