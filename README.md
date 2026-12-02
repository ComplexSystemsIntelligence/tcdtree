<p align="center"><img src="https://raw.githubusercontent.com/ComplexSystemsIntelligence/tcdtree/main/docs/_static/banner.png" alt="tcdtree: temporally consistent decision trees for early warning on shrinking risk sets"></p>

# tcdtree: temporally consistent decision trees

[![tests](https://github.com/ComplexSystemsIntelligence/tcdtree/actions/workflows/ci.yml/badge.svg)](https://github.com/ComplexSystemsIntelligence/tcdtree/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/tcdtree.svg)](https://pypi.org/project/tcdtree/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24734689.svg)](https://doi.org/10.5281/zenodo.24734689)
[![docs](https://img.shields.io/badge/docs-gallery%20%2B%20API-285780)](https://complexsystemsintelligence.github.io/tcdtree)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ComplexSystemsIntelligence/tcdtree/blob/main/notebooks/tcdtree_tour.ipynb)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/ComplexSystemsIntelligence/tcdtree/blob/main/LICENSE)

Early-warning systems decide about students, customers or patients while information
still arrives and the group that can be helped shrinks. A classifier fitted to the
complete history can test late observations before early ones and learn from entries
that a departure itself produced; its accuracy at the end of the observation window
says little about whether the alarms came in time.

**tcdtree** implements the *temporally consistent decision tree* (TCDT): a single
staged tree whose stages follow the decision times. Each stage uses only what is known
at its time, its subtrees are learned from the objects still undecided and at risk, and
its cells raise the alarm, defer the decision or clear the object. Every object follows
one rule that can be read in the order of time. In *hazard mode* the same tree, with
log-rank splits and Kaplan–Meier cells, is a discrete-time survival model for censored
follow-up that reduces to the Kaplan–Meier estimator without splits.

The package also implements the evaluation protocol of the accompanying paper — alarms
count only while the object is at risk, lead times are measured on the calendar, policies
are compared at matched alarm workloads and trained only on labels known at deployment —
together with the reference policies, the data sets and the scripts that reproduce the
paper's results on the public data.

| Module | Contents |
|---|---|
| `tcdtree.TCDT` | the staged tree: warning mode (flag / defer / clear) and censoring-aware hazard mode; online prediction, per-object explanations, rule listings, survival along paths, JSON persistence, matplotlib and TikZ drawings |
| `tcdtree.ctree` | conditional-inference split selection (Hothorn, Hornik & Zeileis 2006), cross-checked against `partykit::ctree` split by split |
| `tcdtree.StagedData` | state tables of a shrinking risk set, built from lists of tables, wide tables or **raw event logs**; retrospective and person-period tables |
| `tcdtree.policies` | landmark and filtered tree cascades, landmark survival trees, logistic and forest cascades, first-stage tree, unconstrained trees fitted in retrospect (end of window and online); `run_policies`, `repeated_cv`, `compare_policies`, thresholds for a target workload |
| `tcdtree.metrics`, `tcdtree.evaluation` | timely and ahead sensitivity, calendar lead, workload, event fate; IPCW interval Brier score, concordance; clustered bootstrap and paired differences |
| `tcdtree.hazard` | one-period hazards from the hazard tree, the life table, a person-period tree and a logistic hazard model, with their scores |
| `tcdtree.datasets` | the key-task and path-dependent synthetic processes, the PBC sequential data (bundled, verified) and OULAD (downloaded once, verified by SHA-256) |
| `tcdtree.viz`, `tcdtree.tikz` | staged-tree drawings, the fate of the events, risk sets, survival paths, operating curves |
| `tcdtree.dashboard` | an interactive Streamlit dashboard (`tcdtree dashboard`) |

## Installation

```bash
pip install tcdtree                 # from PyPI
pip install "tcdtree[dashboard]"    # with the interactive dashboard
pip install git+https://github.com/ComplexSystemsIntelligence/tcdtree   # development version
```

Python ≥ 3.10; depends on numpy, pandas, scipy, scikit-learn and matplotlib.

## Quick start

```python
import tcdtree as tc

data = tc.datasets.make_key_task_process(n=3000, seed=1)    # 4 decision times, shrinking risk set
train, test = data.train_test_split(0.4, seed=1)

model = tc.TCDT(maxdepth=1).fit(data.subset(train))         # alpha=0.05, minsplit=20, minbucket=7, tau=0.5
print(model.to_text())                                       # the staged rule, in the order of time
alarms = model.predict(data.subset(test))                    # pred, stage (alarm time), action, cell, risk
model.explain(test[0], data.subset(test))                    # the path of one object
model.plot()                                                 # matplotlib drawing; model.to_tikz() for LaTeX

# timing-aware comparison with the reference policies
tc.compare_policies(data, train, test)
```

From an event log (one row per record; the state of a variable at `t_k` is its last
record available by `t_k`, and an object is at risk until it leaves):

```python
data = tc.StagedData.from_event_log(log, exits, decision_times=[30, 60, 120, 180], horizon=270)
```

Hazard mode on censored follow-up:

```python
pbc = tc.datasets.load_pbcseq()                             # 312 patients, yearly decisions
hz = tc.TCDT(mode="hazard").fit(pbc)                        # log-rank splits, Kaplan-Meier cells
hz.survival(pbc)                                             # survival beyond t_{k+1} along each path
```

## Dashboard

```bash
pip install "tcdtree[dashboard]"
tcdtree dashboard
```

Choose a data set (synthetic processes, PBC, OULAD or your own event log), set the
parameters, read the tree and its rules, compare it with the reference policies, follow
the decisions about a single object and inspect the hazard mode.

## Illustrative applications

The accompanying article illustrates the method on four processes: synthetic processes
that isolate the retrospective trap and path dependence, early warning in online learning
(OULAD), hazard estimation on censored clinical follow-up (PBC) and student dropout in a
bachelor programme. The first three run from the package alone:

```bash
tcdtree reproduce synthetic pbc oulad     # the main comparison tables against the published values
```

The [`paper/`](https://github.com/ComplexSystemsIntelligence/tcdtree/tree/main/paper) folder holds the complete analysis scripts, which run unchanged on
the package and recompute the numbers, tables and figures on the public data (the
student-dropout records are pseudonymised institutional data that cannot be shared).
See the [applications page](https://complexsystemsintelligence.github.io/tcdtree/applications.html)
of the documentation and [`paper/README.md`](https://github.com/ComplexSystemsIntelligence/tcdtree/blob/main/paper/README.md).

## Documentation

Documentation, example gallery and API reference:
<https://complexsystemsintelligence.github.io/tcdtree>

## Citing

If you use tcdtree, please cite the paper and the software (see `CITATION.cff`):

> L. Gadár, J. Abonyi, Temporally consistent decision trees for early warning and hazard estimation on shrinking risk sets (submitted, 2026).
>
> L. Gadár, J. Abonyi, *tcdtree: temporally consistent decision trees in Python*, version 1.0, Zenodo, 2026. https://doi.org/10.5281/zenodo.24734690

## Acknowledgments

Developed at the University of Pannonia, Veszprém, by the
[Complex Systems Intelligence](https://complexsystemsintelligence.github.io) group
([abonyilab.com](https://www.abonyilab.com)). The research was supported by the National
Research, Development and Innovation Office of Hungary (NKFIH) through the project
ADVANCED_26 157695, and by the TKP2021-NVA-10 project of the Ministry of Culture and
Innovation of Hungary.

## License

MIT. The bundled PBC table remains under the terms of its source (R package `survival`);
the OULAD data are CC BY 4.0 and are not redistributed.
