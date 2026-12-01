"""Build notebooks/tcdtree_tour.ipynb (the Colab tour); run with --execute to store outputs."""
import os
import sys

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "notebooks", "tcdtree_tour.ipynb")
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# A tour of tcdtree — temporally consistent decision trees\n\n"
       "[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
       "(https://colab.research.google.com/github/ComplexSystemsIntelligence/tcdtree/blob/main/notebooks/tcdtree_tour.ipynb)\n\n"
       "Early-warning systems decide while information still arrives and the group that can be helped shrinks. "
       "A *temporally consistent decision tree* (TCDT) is one staged tree whose stages follow the decision times: "
       "each stage uses only what is known at its time, its subtrees are learned from the objects still undecided "
       "and at risk, and its cells raise the alarm, defer the decision or clear the object.\n\n"
       "This notebook fits a tree, shows why accuracy at the end of the window misleads, compares policies under the "
       "timing-aware protocol, runs the hazard mode on censored clinical data, builds state tables from an event log "
       "and recomputes the main tables of the paper."),
    code("%pip install -q tcdtree"),
    code("import matplotlib.pyplot as plt\nimport tcdtree as tc\nfrom tcdtree import viz\nprint(tc.__version__)"),
    md("## 1. A first staged tree\n\nThe key-task process: after period *k* an object leaves with a probability that "
       "depends on the first task of that period. Decisions are taken after every period on the objects still at risk."),
    code("data = tc.datasets.make_key_task_process(n=3000, seed=1)\ntrain, test = data.train_test_split(0.4, seed=1)\n"
         "data.summary()"),
    code("model = tc.TCDT(maxdepth=1).fit(data.subset(train))\nprint(model.to_text())"),
    code("fig, ax = plt.subplots(figsize=(11, 3.8))\nmodel.plot(ax=ax)\nplt.show()"),
    code("model.rules()"),
    md("Every object follows one rule; `explain` lists the tests it answered."),
    code("flagged = model.predict(data.subset(test)).query('pred == 1').index\nmodel.explain(flagged[0], data.subset(test))"),
    md("## 2. Accurate at the end of the window, late in practice\n\nA tree fitted to the retrospective table "
       "(every variable at every decision time) uses entries that a departure produced. It looks excellent at the "
       "end of the window but flags few events while they can still be acted on."),
    code("res = tc.run_policies(data, None, train, test,\n"
         "                      models=('tcdt', 'landmark', 'filtered', 'logit', 'stage1', 'retro_path', 'retro'))\n"
         "res.set_index('model')[['accuracy', 'sensitivity', 'timely_sensitivity', 'precision']].round(3)"),
    code("fig, ax = plt.subplots(figsize=(6.5, 3.4))\nviz.plot_fate(res, ax=ax)\nplt.tight_layout(); plt.show()"),
    md("## 3. Hazard mode on censored follow-up (PBC)\n\nWith log-rank splits and Kaplan–Meier cells the tree is a "
       "discrete-time survival model; without splits it reproduces the Kaplan–Meier estimate."),
    code("import numpy as np\nfrom tcdtree.metrics import kaplan_meier\npbc = tc.datasets.load_pbcseq()\n"
         "life = tc.TCDT(mode='hazard', maxdepth=0).fit(pbc)\n"
         "print(np.cumprod(1 - np.array(life.stage_hazards())))\n"
         "print(kaplan_meier(pbc.meta['futime'], pbc.meta['status'] == 2, [365, 730, 1095, 1460]))"),
    code("X = tc.impute_median(pbc.X, pbc.ids)\n"
         "hz = tc.TCDT(mode='hazard').fit(X, pbc.y_stage, time=pbc.time, interval_length=pbc.interval_length)\n"
         "hz.names_ = pbc.names\nprint(hz.to_text())\n"
         "fig, ax = plt.subplots(figsize=(5.4, 3.4)); viz.plot_survival_paths(hz, pbc, ax=ax); plt.show()"),
    md("## 4. Your own data: from an event log\n\nOne row per record (`id, time, variable, value`) and one exit per "
       "object. The state of a variable at a decision time is its last record available by then."),
    code("import pandas as pd\n"
         "log = pd.DataFrame({'id': [1, 1, 2, 2, 3, 3, 4], 'time': [0.5, 1.5, 0.5, 1.2, 0.8, 1.9, 0.3],\n"
         "                    'variable': ['A', 'B', 'A', 'A', 'A', 'B', 'A'], 'value': [1, 0, 0, 1, 1, 1, 0]})\n"
         "exits = pd.DataFrame({'id': [1, 2, 3, 4], 'exit_time': [None, 2.5, 1.5, None], 'event': [0, 1, 1, 0]})\n"
         "d = tc.StagedData.from_event_log(log, exits, decision_times=[1, 2], horizon=3)\nd.X"),
    md("## 5. The main tables of the paper\n\nRecomputed with the package and printed next to the published values "
       "(about a minute; `oulad` downloads the 47 MB archive once)."),
    code("from tcdtree.reproduce import reproduce\nout = reproduce(which=('synthetic', 'pbc'), n_jobs=-1)"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                 "language_info": {"name": "python"}, "colab": {"provenance": []}})
if "--execute" in sys.argv:
    from nbclient import NotebookClient
    run = nbf.v4.new_notebook(cells=[c for c in cells if not (c.cell_type == "code" and c.source.startswith("%pip"))],
                              metadata=nb.metadata)
    NotebookClient(run, timeout=900, kernel_name="python3").execute()
    print("executed without errors")
nbf.write(nb, OUT)
print("written", os.path.abspath(OUT))
