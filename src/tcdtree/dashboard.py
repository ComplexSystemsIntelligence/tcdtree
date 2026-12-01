"""Interactive dashboard of tcdtree (run with ``tcdtree dashboard`` or ``streamlit run``).

Fit a temporally consistent decision tree on the synthetic processes, the PBC
or OULAD data of the paper, or on an uploaded event log; read the tree and its
rules; compare it with the reference policies under the timing-aware
protocol; follow the path of a single object; and inspect the hazard mode.
"""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import tcdtree as tc  # noqa: E402
from tcdtree import viz  # noqa: E402

BRAND = "#285780"
st.set_page_config(page_title="tcdtree — temporally consistent decision trees", layout="wide")
st.markdown(f"""<style>
h1, h2, h3 {{ color: {BRAND}; font-family: Raleway, sans-serif; font-weight: 800; }}
div[data-testid="stMetricValue"] {{ color: {BRAND}; }}
</style>""", unsafe_allow_html=True)

SOURCES = ["Synthetic: key-task process", "Synthetic: process H (path-dependent later rule)",
           "Synthetic: process P (shared later rule)", "PBC: clinical follow-up (bundled)",
           "OULAD: online learning (downloads 47 MB once)", "Upload: event log (CSV)"]


@st.cache_data(show_spinner="Preparing the data…")
def load(source: str, n: int, seed: int, upload: bytes | None, times: str, horizon: float | None):
    if source.startswith("Synthetic: key"):
        return tc.datasets.make_key_task_process(n=n, seed=seed)
    if source.startswith("Synthetic: process H"):
        return tc.datasets.make_path_process(n=n, scenario="H", seed=seed)
    if source.startswith("Synthetic: process P"):
        return tc.datasets.make_path_process(n=n, scenario="P", seed=seed)
    if source.startswith("PBC"):
        d = tc.datasets.load_pbcseq()
        return d
    if source.startswith("OULAD"):
        return tc.datasets.load_oulad()
    if upload is None:
        return None
    df = pd.read_csv(io.BytesIO(upload))
    log = df[["id", "time", "variable", "value"]].dropna(subset=["variable"])
    exits = df.groupby("id")[["exit_time", "event"]].first().reset_index()
    t = [float(v) for v in times.replace(";", ",").split(",") if v.strip()]
    return tc.StagedData.from_event_log(log, exits, t, horizon=horizon, name="uploaded event log")


def fig_to_st(fig):
    try:
        st.pyplot(fig, clear_figure=True, width="stretch")
    except TypeError:                                   # streamlit < 1.46
        st.pyplot(fig, clear_figure=True, use_container_width=True)


def show_table(df):
    try:
        st.dataframe(df, width="stretch")
    except TypeError:                                   # streamlit < 1.46
        st.dataframe(df, use_container_width=True)


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.sidebar.title("tcdtree")
st.sidebar.caption(f"version {tc.__version__} · [documentation](https://complexsystemsintelligence.github.io/tcdtree)")
source = st.sidebar.selectbox("Data", SOURCES)
n, seed, upload, times, horizon = 2000, 0, None, "", None
if source.startswith("Synthetic"):
    n = st.sidebar.slider("objects", 300, 6000, 2000, 100)
    seed = st.sidebar.number_input("seed", 0, 10_000, 0)
if source.startswith("Upload"):
    st.sidebar.markdown("One row per record with columns `id, time, variable, value, exit_time, event` "
                        "(`exit_time` empty while under observation; `event` = 1 for the event of interest).")
    up = st.sidebar.file_uploader("event log (CSV)", type="csv")
    upload = up.getvalue() if up is not None else None
    times = st.sidebar.text_input("decision times (comma separated)", "1, 2, 3")
    h = st.sidebar.text_input("horizon of the warning target (empty = none)", "")
    horizon = float(h) if h.strip() else None

st.sidebar.subheader("Tree")
mode = st.sidebar.radio("mode", ["warning", "hazard"], horizontal=True,
                        help="warning: flag / defer / clear; hazard: discrete-time hazards with log-rank splits")
big = source.startswith("OULAD")
alpha = st.sidebar.select_slider("significance level α", [0.001, 0.01, 0.05, 0.1], 0.05)
maxdepth = st.sidebar.slider("split levels per stage", 0, 4, 2)
minsplit = st.sidebar.number_input("smallest node split", 2, 2000, 200 if big else 20)
minbucket = st.sidebar.number_input("smallest child", 1, 1000, 100 if big else 7)
tau = st.sidebar.slider("alarm threshold τ", 0.05, 0.95, 0.5, 0.05, disabled=mode == "hazard")

data = load(source, n, seed, upload, times, horizon)
st.title("Temporally consistent decision trees")
st.caption("Early warning and hazard estimation on shrinking risk sets — L. Gadár, J. Abonyi")
if data is None:
    st.info("Upload an event log to start.")
    st.stop()

if data.extras.get("train_ids") is not None:
    train, test = data.extras["train_ids"], data.extras["test_ids"]
    split_note = "temporal hold-out of the paper"
else:
    frac = st.sidebar.slider("test share", 0.1, 0.6, 0.3, 0.05)
    train, test = data.train_test_split(frac, seed=seed)
    split_note = f"random split ({int(frac * 100)}% test)"
par = tc.Params(alpha=alpha, minsplit=int(minsplit), minbucket=int(minbucket), maxdepth=int(maxdepth), tau=float(tau))
if source.startswith("PBC"):
    Xfit = tc.impute_median(data.X, train)
    data = tc.StagedData(Xfit, data.y, y_stage=data.y_stage, time=data.time, interval_length=data.interval_length,
                         times=data.times, event_time=data.event_time, names=data.names, meta=data.meta,
                         name=data.name, extras=data.extras)

tab_data, tab_tree, tab_cmp, tab_obj, tab_about = st.tabs(
    ["Data and risk sets", "The tree", "Policies compared", "Follow an object", "About"])

with tab_data:
    st.subheader(data.name or "Data")
    if data.description:
        st.write(data.description)
    c1, c2, c3 = st.columns(3)
    c1.metric("objects at the first decision time", f"{data.n:,}")
    c2.metric("decision times", data.K)
    if data.y is not None:
        c3.metric("events (resolved objects)", f"{int(data.y.sum()):,} / {len(data.y):,}")
    left, right = st.columns([1.2, 1])
    with left:
        show_table(data.summary())
    with right:
        fig, ax = plt.subplots(figsize=(4.6, 2.8))
        viz.plot_risk_sets(data, ax=ax)
        fig_to_st(fig)

with tab_tree:
    sub = data.subset(train)
    if mode == "warning":
        model = tc.TCDT(par).fit(sub)
    else:
        model = tc.TCDT(par, mode="hazard").fit(sub)
    s = model.summary()
    c = st.columns(4)
    c[0].metric("splits", s["splits"])
    c[1].metric("final cells", s["decision_leaves"] if mode == "warning" else len(model.rules()))
    c[2].metric("alarm cells", s["flag_leaves"] if mode == "warning" else "–")
    c[3].metric("temporal consistency index", f"{s['tci']:.2f}")
    fig = plt.figure(figsize=(12, 5))
    ax = fig.add_subplot(111)
    viz.plot_tree(model, ax=ax)
    fig_to_st(fig)
    st.markdown("**Rules**, each checked in the order of time:")
    show_table(model.rules())
    d1, d2, d3 = st.columns(3)
    d1.download_button("TikZ picture", model.to_tikz(standalone=True), "tcdt_tree.tex")
    d2.download_button("tree (JSON)", model.to_json(), "tcdt_tree.json")
    d3.download_button("rules (CSV)", model.rules().to_csv(), "tcdt_rules.csv")
    if mode == "hazard":
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        viz.plot_survival_paths(model, data, ax=ax)
        ax.set_title("estimated survival along the paths of the hazard tree", fontsize=9, loc="left")
        fig_to_st(fig)

with tab_cmp:
    if data.y is None:
        st.info("This data set has no warning target.")
    else:
        st.write(f"Evaluation on the test objects ({split_note}). *Timely* counts an alarm only if it is raised "
                 "while the object is still at risk; the retrospective trees use the table that can only be "
                 "assembled after the last decision time.")
        default = ["tcdt", "landmark", "filtered", "logit", "stage1", "retro_path", "retro"]
        options = ["tcdt", "landmark", "filtered", "survtree", "logit", "forest", "stage1", "retro_path", "retro"]
        models = st.multiselect("policies", options, default=default,
                                format_func=lambda m: tc.POLICY_LABELS.get(m, m))
        if st.button("Run the comparison", type="primary"):
            with st.spinner("Fitting the policies…"):
                res = tc.run_policies(data.X, data.y, train, test, par, models=tuple(models),
                                      retrospective=data.extras.get("wide"))
            res["alarms"] = (res["tp"] + res["fp"]) / (res[["tp", "fp", "tn", "fn"]].sum(axis=1))
            show = res.set_index("model")[["accuracy", "sensitivity", "timely_sensitivity", "ahead_sensitivity",
                                           "precision", "alarms"]]
            show.index = [tc.POLICY_LABELS.get(m, m) for m in show.index]
            show_table(show.round(3))
            fig, ax = plt.subplots(figsize=(6.2, 0.36 * len(models) + 1.2))
            viz.plot_fate(res, ax=ax)
            fig_to_st(fig)

with tab_obj:
    if mode != "warning":
        st.info("Switch to warning mode to follow the decisions about an object.")
    else:
        pred = model.predict(data.subset(test))
        kind = st.radio("show", ["flagged", "not flagged", "any"], horizontal=True)
        pool = pred.index if kind == "any" else pred.index[(pred["pred"] == (1 if kind == "flagged" else 0)).to_numpy()]
        if len(pool):
            oid = st.selectbox("object", list(pool[:500]))
            show_table(model.explain(oid, data.subset(test)))
            if data.y is not None and oid in data.y.index:
                st.write(f"Observed outcome: **{'event' if data.y.loc[oid] == 1 else 'no event'}**, "
                         f"last decision time at risk: **t{int(data.last_stage.loc[oid])}**")

with tab_about:
    st.markdown("""
A **temporally consistent decision tree** (TCDT) is a single tree whose stages follow the decision times
of a process that is still unfolding. The splits of a stage use only what is known at that time; the
subtree of a stage is grown on the objects that earlier stages left undecided and that are still at risk;
every cell raises the alarm, defers the decision to the next decision time, or clears the object.
Within a stage the tree is grown by conditional inference. In **hazard mode** the same construction, with
log-rank splits and Kaplan–Meier cells, is a discrete-time survival model that reduces to the
Kaplan–Meier estimator without splits.

The method is a choice for its structure — when the decision path matters to the user — rather than for
accuracy: each object follows one rule that can be read in the order of time.

*Code:* https://github.com/ComplexSystemsIntelligence/tcdtree · MIT licence.
Supported by the National Research, Development and Innovation Office of Hungary (NKFIH, ADVANCED_26 157695).
""")
