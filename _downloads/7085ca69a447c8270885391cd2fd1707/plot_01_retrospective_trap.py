"""
Accurate at the end of the window, late in practice
===================================================

A tree fitted to the retrospective table — every variable at every decision time — can
only be assembled after the last decision time. For objects that left early, the table
holds entries that stand in for observations never made, and these entries encode the
departure. Evaluated at the end of the window such a tree looks excellent; applied online
it flags few events while they can still be acted on.
"""
import matplotlib.pyplot as plt

import tcdtree as tc
from tcdtree import viz

data = tc.datasets.make_key_task_process(n=4000, seed=1)
ids = data.ids
res = tc.run_policies(data, None, ids[:1000], ids[1000:],
                      models=("tcdt", "landmark", "filtered", "logit", "stage1", "retro_path", "retro"))
res.set_index("model")[["accuracy", "sensitivity", "timely_sensitivity", "precision"]].round(3)

# %%
# The fate of the true events: flagged while still at risk (blue), only after leaving
# (orange), or never (grey). Accuracy on the right.
fig, ax = plt.subplots(figsize=(6.5, 3.4))
viz.plot_fate(res, ax=ax)
plt.tight_layout()
plt.show()

# %%
# The retrospective table of the three students of the paper: the shaded entries of
# student 3, who left after the first semester, are filled values that encode the departure.
tc.datasets.load_toy().retrospective_table()
