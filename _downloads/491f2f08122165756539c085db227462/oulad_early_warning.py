"""
Early warning in online learning (OULAD)
========================================

The Open University Learning Analytics Dataset records 32,593 registrations in seven
distance-learning modules. Decisions are taken 30, 60, 120 and 180 days after the start;
a registration is at risk while the student has not unregistered; the event is a final
result of withdrawn or fail. The archive (47 MB) is downloaded once from the UCI Machine
Learning Repository and checked against the SHA-256 of the archive used in the paper.

This example is not executed when the documentation is built.
"""
import tcdtree as tc

data = tc.datasets.load_oulad()
train, test = data.extras["train_ids"], data.extras["test_ids"]   # 2013B-2014B / 2014J
par = tc.Params(alpha=0.05, minsplit=200, minbucket=100, maxdepth=2, tau=0.5)
res = tc.run_policies(data.X, data.y, train, test, par, retrospective=data.extras["wide"],
                      models=("tcdt", "landmark", "filtered", "survtree", "logit", "forest", "stage1",
                              "retro_path", "retro"))
print(res.set_index("model")[["accuracy", "sensitivity", "timely_sensitivity", "precision"]].round(3))

model = tc.TCDT(par).fit(data.subset(train))
print(model.to_text())
