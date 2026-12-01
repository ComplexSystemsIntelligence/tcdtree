"""Validation against external references.

* the split selection against ``partykit::ctree`` (R) on 40 simulated data sets,
* the package against the module that produced the published results
  (``tests/reference/tcdt_paper_r3.py``), decision for decision,
* selected per-replicate results of the paper (synthetic key-task process and
  the first repeat of the PBC cross-validation).
"""
import importlib.util
import os

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

import tcdtree as tc
from tcdtree.ctree import _Counter, grow

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "data")


def _reference_module():
    import sys
    if "tcdt_paper_r3" in sys.modules:
        return sys.modules["tcdt_paper_r3"]
    spec = importlib.util.spec_from_file_location("tcdt_paper_r3", os.path.join(HERE, "reference", "tcdt_paper_r3.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["tcdt_paper_r3"] = mod                  # dataclasses look the module up while it is executed
    spec.loader.exec_module(mod)
    return mod


REF = _reference_module()
TREE_MODELS = ("tcdt", "landmark", "filtered", "retro", "retro_path", "retro_na_path", "survtree", "stage1")


# ----------------------------------------------------------------------------
# partykit::ctree
# ----------------------------------------------------------------------------
def _python_splits(X, y):
    root = grow(X, y, 0, tc.Params(alpha=0.05, minsplit=20, minbucket=7, maxdepth=3), _Counter())
    out = []

    def visit(node):
        if node.kind == "split":
            out.append(f"{node.feature}|{node.left.n}|{node.right.n}")
            visit(node.left)
            visit(node.right)

    visit(root)
    return ";".join(out)


def test_splits_equal_partykit_ctree():
    """The 40 data sets of the cross-check: same variables, node and child sizes as partykit 1.2-29."""
    ref = pd.read_csv(os.path.join(DATA, "partykit_structure.csv")).fillna("").set_index("name")["structure"]
    n_splits = 0
    for s in range(20):
        Xs, y, _, _ = tc.datasets.simulate(n=400, seed=100 + s)
        d = Xs[1]
        assert _python_splits(d, y.loc[d.index].to_numpy(int)) == ref[f"bin_{s}"]
        rng = np.random.default_rng(500 + s)
        z = pd.DataFrame(rng.normal(size=(300, 6)), columns=[f"z{j}" for j in range(6)])
        z["z5"] = np.round(z["z5"])
        eta = 1.2 * (z.z0 > 0.3) + 0.9 * (z.z1 < -0.2) * (z.z0 <= 0.3) + 0.5 * z.z5 - 0.6
        yy = (rng.random(300) < 1 / (1 + np.exp(-eta))).astype(int).to_numpy()
        got = _python_splits(z, yy)
        assert got == ref[f"num_{s}"]
        n_splits += got.count("|") // 2 + ref[f"bin_{s}"].count("|") // 2
    assert n_splits == 73


# ----------------------------------------------------------------------------
# The module of the paper
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 7])
def test_policies_equal_paper_module(seed):
    X, y, _, ys = REF.simulate(n=900, seed=seed)
    ids = X[0].index
    tr, te = ids[:600], ids[600:]
    models = TREE_MODELS + ("logit", "majority")
    for par in (REF.Params(), REF.Params(maxdepth=1, tau=0.4)):
        a = REF.run_policies(X, y, tr, te, par, models=models)
        b = tc.run_policies(X, y, tr, te, tc.Params(**par.__dict__), models=models)
        assert_frame_equal(a, b, check_dtype=False)
    t1, t2 = REF.TCDT(REF.Params()).fit(X, y), tc.TCDT().fit(X, y)
    assert REF.tree_to_dict(t1.root) == tc.tree_to_dict(t2.root)
    h1, h2 = REF.TCDT(REF.Params(), mode="hazard").fit(X, ys), tc.TCDT(mode="hazard").fit(X, ys)
    assert_frame_equal(h1.hazards(X), h2.hazards(X))


def test_censored_hazard_predictions_equal_paper_module():
    d = tc.datasets.load_pbcseq()
    ids = d.ids
    tr, te = ids[::2], ids[1::2]
    Xtr, Xte = tc.subset(d.X, tr), tc.subset(d.X, te)
    sel = lambda L: [s.loc[s.index.intersection(tr)] for s in L]  # noqa: E731
    Xtri = tc.impute_median(Xtr, tr)
    Xtei = [x.fillna(Xtr[k].median()) for k, x in enumerate(Xte)]
    p1 = REF.hazard_predictions(Xtri, sel(d.y_stage), Xtei, REF.Params(), time_tr=sel(d.time),
                                interval_length=d.interval_length)
    p2 = tc.hazard_predictions(Xtri, sel(d.y_stage), Xtei, tc.Params(), time_tr=sel(d.time),
                               interval_length=d.interval_length)
    for m in ("tcdt_hazard", "km", "pp_tree", "logit_hazard"):
        for a, b in zip(p1[m], p2[m]):
            assert_series_equal(a, b)


# ----------------------------------------------------------------------------
# Published per-replicate results
# ----------------------------------------------------------------------------
def test_key_task_replicates_of_the_paper():
    """Replicates 0-4 of the key-task process (1000 training, 3000 test objects)."""
    ref = pd.read_csv(os.path.join(DATA, "paper_key_task_reps0to4.csv"))
    cols = ["accuracy", "sensitivity", "specificity", "timely_sensitivity", "ahead_sensitivity", "tp", "fp", "fn", "tn"]
    for rep in range(5):
        Xa, ya, _, _ = tc.datasets.simulate(n=4000, seed=10_000 * 1000 + rep)
        ids = Xa[0].index
        res = tc.run_policies(Xa, ya, ids[:1000], ids[1000:], tc.Params(),
                              models=("tcdt", "landmark", "filtered", "retro", "stage1", "logit"), seed=rep)
        got = res.set_index("model")
        exp = ref[ref.rep == rep].set_index("model")
        for m in exp.index:
            np.testing.assert_allclose(got.loc[m, cols].to_numpy(float), exp.loc[m, cols].to_numpy(float),
                                       rtol=0, atol=1e-12, err_msg=f"rep {rep}, {m}")


def test_pbc_cross_validation_repeat_of_the_paper():
    """Repeat 0 of the five-fold cross-validation on PBC (death within five years)."""
    from sklearn.model_selection import StratifiedKFold
    ref = pd.read_csv(os.path.join(DATA, "paper_pbc_cv_repeat0.csv")).set_index("model")
    d = tc.datasets.load_pbcseq().resolved_data()
    X, y = d.X, d.y
    ids = X[0].index
    models = ("tcdt", "landmark", "filtered", "retro", "stage1", "logit")
    pooled = {}
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=1).split(ids, y.loc[ids]):
        Xi = tc.impute_median(X, ids[tr])
        _, preds = tc.run_policies(Xi, y, ids[tr], ids[te], tc.Params(), models=models, seed=1,
                                   return_predictions=True)
        for m, p in preds.items():
            pooled.setdefault(m, []).append(p)
    for m in models:
        p = pd.concat(pooled[m])
        got = tc.classification_metrics(y.loc[p.index], p["pred"])
        for c in ("tp", "fp", "fn", "tn"):
            assert got[c] == int(ref.loc[m, c]), (m, c)
