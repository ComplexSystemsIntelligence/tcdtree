"""
Separate subtrees when the later rule depends on the path
=========================================================

A cascade of one tree per decision time can be written as one staged tree in which all
deferred cells share the same later subtree (the *filtered cascade*). The TCDT instead
grows a subtree in every deferred cell, so the rule applied at ``t_2`` may depend on how
an object arrived. In process H the task that drives later departures depends on the
period-1 cell; in process P it is the same for everybody.
"""
import pandas as pd

import tcdtree as tc

rows = []
for scenario in ("H", "P"):
    for seed in range(5):
        d = tc.datasets.make_path_process(n=4000, scenario=scenario, seed=3_000_000 + seed)
        ids = d.resolved
        res = tc.run_policies(d, None, ids[:1000], ids[1000:], models=("tcdt", "filtered")).set_index("model")
        rows.append({"process": scenario, "seed": seed,
                     "accuracy TCDT - filtered": res.loc["tcdt", "accuracy"] - res.loc["filtered", "accuracy"],
                     "rules TCDT": res.loc["tcdt", "rules"], "rules filtered": res.loc["filtered", "rules"]})
pd.DataFrame(rows).groupby("process").mean(numeric_only=True).round(3)

# %%
# In process H the TCDT is more accurate with far fewer rules: each deferred cell finds
# its own driver with one split, whereas a pooled tree must first spend its split levels
# on identifying the cell. In process P the pooled tree uses all deferred objects and is
# slightly better. Comparing the two on real data shows which case applies.
d = tc.datasets.make_path_process(n=2000, scenario="H", seed=1)
print(tc.TCDT().fit(d).to_text())
