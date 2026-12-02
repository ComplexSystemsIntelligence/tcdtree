"""
A first temporally consistent decision tree
===========================================

Objects pass through four periods; in each period they attempt new tasks, and after
period ``k`` they leave with a probability that depends on the first task of that period
(the *key task*). Decisions are taken after every period on the objects still at risk.

The staged tree tests at ``t_k`` only what is known at ``t_k``, grows the subtree of the
next decision time on the objects it deferred that are still present, and ends every path
in a cell that raises the alarm, defers or clears.
"""
import matplotlib.pyplot as plt

import tcdtree as tc

data = tc.datasets.make_key_task_process(n=2000, seed=0)
print(data)
data.summary()

# %%
# Fit with one split level per stage and read the rule in the order of time.
model = tc.TCDT(maxdepth=1).fit(data)
print(model.to_text())

# %%
# The same tree as a picture: one band per decision time; shaded cells raise the alarm
# (the darker, the earlier), dashed cells defer, white cells end without an alarm.
fig, ax = plt.subplots(figsize=(10, 3.6))
model.plot(ax=ax)
plt.show()

# %%
# Every object follows exactly one rule.
model.rules()
