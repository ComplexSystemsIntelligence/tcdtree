"""
Hazard mode on censored clinical follow-up
==========================================

The sequential Mayo Clinic data on primary biliary cirrhosis follow 312 patients;
decisions are taken at enrolment and after one, two and three years. Patients are
censored or transplanted at arbitrary times during follow-up. In hazard mode no cell is
final: splits use log-rank scores and every cell carries the Kaplan-Meier hazard of its
year, so the tree without splits reproduces the Kaplan-Meier estimate.
"""
import matplotlib.pyplot as plt
import numpy as np

import tcdtree as tc
from tcdtree import viz
from tcdtree.metrics import kaplan_meier

pbc = tc.datasets.load_pbcseq()
life = tc.TCDT(mode="hazard", maxdepth=0).fit(pbc)
s_tree = np.cumprod(1 - np.array(life.stage_hazards()))
s_km = kaplan_meier(pbc.meta["futime"], pbc.meta["status"] == 2, [365, 730, 1095, 1460])
print(np.c_[s_tree, s_km])

# %%
# With splits, risk groups form and re-form as the laboratory values change.
X = tc.impute_median(pbc.X, pbc.ids)
hz = tc.TCDT(mode="hazard").fit(X, pbc.y_stage, time=pbc.time, interval_length=pbc.interval_length)
hz.names_ = pbc.names
print(hz.to_text())

# %%
fig, ax = plt.subplots(figsize=(5.4, 3.4))
viz.plot_survival_paths(hz, pbc, ax=ax)
ax.set_xlabel("days since enrolment")
plt.tight_layout()
plt.show()
