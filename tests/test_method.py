"""Properties of the method stated in the paper, and the public interface."""
import numpy as np
import pandas as pd
import pytest

import tcdtree as tc
from tcdtree.metrics import kaplan_meier


@pytest.fixture(scope="module")
def key():
    return tc.datasets.make_key_task_process(n=1200, seed=3)


def test_temporal_consistency_by_construction(key):
    m = tc.TCDT().fit(key)
    assert m.summary()["tci"] == 1.0
    for nd in m.nodes():
        if nd.kind == "split":
            assert nd.feature in key.X[nd.stage - 1].columns


def test_predict_equals_object_by_object_reference(key):
    m = tc.TCDT().fit(key)
    a, b = m.predict(key), m.predict_slow(key)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


def test_non_anticipation(key):
    """Whether an object is flagged by t_k depends only on what is known by t_k."""
    m = tc.TCDT().fit(key)
    base = m.predict(key)
    rng = np.random.default_rng(0)
    for k in range(1, key.K):
        Xmod = [x.copy() for x in key.X]
        for j in range(k, key.K):                       # scramble everything recorded after t_k
            Xmod[j][:] = rng.integers(0, 2, size=Xmod[j].shape).astype(float)
        p = m.predict(Xmod)
        flagged_by_k = base[(base["pred"] == 1) & (base["stage"] <= k)].index
        assert (p.loc[flagged_by_k, "pred"] == 1).all() and (p.loc[flagged_by_k, "stage"] == base.loc[flagged_by_k, "stage"]).all()
        not_by_k = base.index.difference(flagged_by_k)
        assert not ((p.loc[not_by_k, "pred"] == 1) & (p.loc[not_by_k, "stage"] <= k)).any()


def test_hazard_mode_without_splits_is_kaplan_meier():
    """Censoring-aware hazard tree without splits = Kaplan-Meier at the decision times (PBC)."""
    d = tc.datasets.load_pbcseq()
    m = tc.TCDT(mode="hazard", maxdepth=0).fit(d)
    S = m.survival(d)
    b = d.meta
    km = kaplan_meier(b["futime"], b["status"] == 2, [365, 730, 1095, 1460])
    got = S.loc[d.X[-1].index[0]].to_numpy()            # an object at risk at every decision time
    np.testing.assert_allclose(np.cumprod(1 - np.array(m.stage_hazards())), km, atol=1e-12)
    np.testing.assert_allclose(got, km, atol=1e-12)
    assert round(float(got[-1]), 6) == 0.756537         # four-year survival reported in the paper


def test_cell_hazards_average_to_marginal_without_censoring(key):
    m = tc.TCDT(mode="hazard").fit(key.X, key.y_stage)
    for k in range(1, key.K + 1):
        cells = [n for n in m.nodes() if n.kind == "leaf" and n.stage == k]
        n = sum(c.n for c in cells)
        assert np.isclose(sum(c.n * c.risk for c in cells) / n, key.y_stage[k - 1].mean())


def test_json_round_trip(key, tmp_path):
    m = tc.TCDT().fit(key)
    p = tmp_path / "tree.json"
    m.to_json(p)
    m2 = tc.TCDT.from_json(p)
    pd.testing.assert_frame_equal(m.predict(key), m2.predict(key))
    assert m2.to_text() == m.to_text()


def test_rules_and_explanation(key):
    m = tc.TCDT().fit(key)
    rules = m.rules()
    assert len(rules) == m.summary()["decision_leaves"]
    assert rules["n"].sum() > 0
    i = key.ids[0]
    e = m.explain(i, key)
    p = m.predict(key).loc[i]
    last = e.iloc[-1]
    assert last["answer"] in ("alarm", "no alarm") or last["answer"].startswith("no alarm")
    assert (last["answer"] == "alarm") == (p["pred"] == 1)
    assert int(last["decision time"]) == int(p["stage"])


def test_params_keyword_interface():
    m = tc.TCDT(alpha=0.01, maxdepth=1, tau=0.3)
    assert (m.par.alpha, m.par.maxdepth, m.par.tau) == (0.01, 1, 0.3)
    with pytest.raises(TypeError):
        tc.TCDT(depth=3)


def test_staged_data_validation():
    X1 = pd.DataFrame({"a": [0.0, 1.0]}, index=[1, 2])
    X2 = pd.DataFrame({"a": [0.0, 1.0]}, index=[1, 3])
    with pytest.raises(ValueError):
        tc.StagedData([X1, X2])


def test_from_event_log():
    log = pd.DataFrame({"id": [1, 1, 2, 2, 3], "time": [0.5, 1.5, 0.5, 1.2, 0.8],
                        "variable": ["A", "B", "A", "A", "A"], "value": [1, 0, 0, 1, 1]})
    exits = pd.DataFrame({"id": [1, 2, 3], "exit_time": [np.nan, 2.5, 1.5], "event": [0, 1, 1]})
    d = tc.StagedData.from_event_log(log, exits, [1, 2], horizon=3)
    assert list(d.X[0].index) == [1, 2, 3] and list(d.X[1].index) == [1, 2]
    assert d.X[1].loc[2, "A"] == 1 and d.X[0].loc[2, "A"] == 0
    assert d.y.to_dict() == {1: 0, 2: 1, 3: 1}
    assert d.y_stage[0].to_dict() == {1: 0, 2: 0, 3: 1}


def test_from_wide_and_toy():
    toy = tc.datasets.load_toy()
    R = toy.retrospective_table()
    assert R.loc[3, "course A@t2"] == 1 and R.loc[3, "course B@t2"] == 1    # outcome-dependent entries
    df = pd.DataFrame({"a1": [1, 0, 1.0], "b2": [0, 1, np.nan], "last": [2, 2, 1], "y": [0, 1, 1]}, index=[1, 2, 3])
    d = tc.StagedData.from_wide(df, {"a1": 1, "b2": 2}, "last", "y")
    assert d.K == 2 and list(d.X[1].index) == [1, 2]


def test_metrics_small_example():
    y = np.array([1, 1, 0, 0, 1])
    pred = np.array([1, 0, 0, 1, 1])
    m = tc.classification_metrics(y, pred)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 1)
    t = tc.timeliness_metrics(y, pred, flag_stage=[1, 1, 1, 2, 3], last_stage=[2, 3, 3, 3, 2])
    assert t["timely_sensitivity"] == pytest.approx(1 / 3) and t["ahead_sensitivity"] == pytest.approx(1 / 3)
    assert tc.interval_brier([0.2, 0.9], [True, False], [1.0, 1.0], 1.0) == pytest.approx((0.04 + 0.01) / 2)
    assert tc.concordance_index([0.9, 0.1, 0.5], [True, False, False], [1, 2, 2]) == 1.0


def test_compare_policies_and_bootstrap(key):
    tr, te = key.train_test_split(0.4, seed=1)
    tab = tc.compare_policies(key, tr, te, models=("tcdt", "filtered", "retro_path", "retro"))
    assert "TCDT" in tab.index and tab.loc["Unconstrained tree, end of window", "accuracy"] > tab.loc["TCDT", "accuracy"]
    _, preds = tc.run_policies(key, None, tr, te, models=("tcdt", "filtered"), return_predictions=True)
    y = key.y.loc[te]
    diff = tc.paired_differences(y, key.last_stage, preds, n_boot=50, seed=0)
    assert set(diff["comparator"]) == {"filtered"}


def test_tikz_and_plots(key, tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from tcdtree import viz
    m = tc.TCDT(maxdepth=1).fit(key)
    tex = m.to_tikz(standalone=True)
    assert "\\begin{tikzpicture}" in tex and "\\documentclass" in tex
    m.plot()
    res = tc.run_policies(key, None, key.ids[:600], key.ids[600:], models=("tcdt", "retro", "retro_path"))
    viz.plot_fate(res)
    viz.plot_risk_sets(key)
    h = tc.TCDT(mode="hazard", maxdepth=1).fit(key.X, key.y_stage)
    viz.plot_survival_paths(h, key)
