"""
From an event log to a staged tree
==================================

In practice the state tables are built from an event log: records with an object, a
time, a variable and a value, and one exit per object. The state of a variable at
``t_k`` is its last record available by ``t_k``; an object is at risk at ``t_k`` while it
has not left. :meth:`tcdtree.StagedData.from_event_log` does exactly this, so nothing
recorded after a decision time can enter the decision.
"""
import numpy as np
import pandas as pd

import tcdtree as tc

rng = np.random.default_rng(3)
n, rows, exits = 1500, [], []
for i in range(n):
    engagement = rng.normal()
    t_exit, event = np.nan, 0
    for week in range(1, 13):
        activity = max(0.0, 5 + 2 * engagement + rng.normal())
        rows.append((i, week, "activity", activity))
        if week % 4 == 0:
            rows.append((i, week + 0.5, "quiz", float(rng.random() < 1 / (1 + np.exp(-engagement)))))
        if rng.random() < 1 / (1 + np.exp(3.2 + 1.4 * engagement)):
            t_exit, event = week + 0.7, 1
            break
    exits.append((i, t_exit, event))
log = pd.DataFrame(rows, columns=["id", "time", "variable", "value"])
exits = pd.DataFrame(exits, columns=["id", "exit_time", "event"])
log.head()

# %%
# Decisions after weeks 3, 6 and 9; the warning target is a departure by week 12.
data = tc.StagedData.from_event_log(log, exits, decision_times=[3, 6, 9], horizon=12)
print(data)
data.summary()

# %%
train, test = data.train_test_split(0.3, seed=0)
model = tc.TCDT(minsplit=40, minbucket=15).fit(data.subset(train))
print(model.to_text())

# %%
# The decisions about one object, test by test.
flagged = model.predict(data.subset(test)).query("pred == 1").index
model.explain(flagged[0], data.subset(test))
