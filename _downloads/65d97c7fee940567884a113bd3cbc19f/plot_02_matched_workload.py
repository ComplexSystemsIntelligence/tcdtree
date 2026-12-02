"""
Comparing policies at the same alarm workload
=============================================

A fixed threshold gives every policy a different share of flagged objects. A fair
comparison fixes the workload: for each target, the threshold of each policy is chosen by
cross-validation on the training objects only (the TCDT and the filtered cascade are
refitted for every threshold, because their later trees depend on it).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import tcdtree as tc

data = tc.datasets.make_key_task_process(n=3000, seed=4)
ids = data.ids
train, test = ids[:1500], ids[1500:]
taus = tuple(np.round(np.arange(0.2, 0.86, 0.1), 2))
rows = []
for model in ("tcdt", "landmark", "filtered"):
    for target in (0.2, 0.3, 0.4):
        tau, _ = tc.choose_tau_for_capacity(data.X, data.y, train, model, target, taus, folds=3)
        r = tc.run_policies(data, None, train, test, models=(model,), tau_by_model={model: tau}).iloc[0]
        rows.append({"policy": tc.POLICY_LABELS[model], "target": target, "tau": tau,
                     "workload": (r.tp + r.fp) / (r.tp + r.fp + r.tn + r.fn), "timely": r.timely_sensitivity})
tab = pd.DataFrame(rows)
tab.round(3)

# %%
fig, ax = plt.subplots(figsize=(4.6, 3.3))
for name, g in tab.groupby("policy"):
    ax.plot(g["workload"], g["timely"], marker="o", label=name)
ax.set_xlabel("realised alarm workload")
ax.set_ylabel("timely sensitivity")
ax.legend(frameon=False)
plt.tight_layout()
plt.show()
