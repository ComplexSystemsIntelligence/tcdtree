"""up_r3_tpt.py -- time-penalised trees (Valla 2024) for the University of Pannonia dropout case.
Run in the scikit-longitudinal environment (Python 3.10, scikit-longitudinal 0.1.10 with
scikit-lexicographical-trees) BEFORE up_r3.py:  python up_r3_tpt.py
gamma and the pruning level are chosen by 5-fold CV accuracy on the training cohorts only (tcdt.run_tpt).
Writes aggregate rows to results_r3/up_r3_tpt_metrics.csv and the CV grid to results_r3/up_r3_tpt_grid.csv;
per-student predictions go to the private folder UP_PRIVATE (default up_private_tmp), which is never published."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import tcdt, up_case

OUT = os.environ.get("UP_OUT", os.path.join("results_r3", "up")); DATA = os.environ.get("UP_DATA", "up_data")
PRIV = os.environ.get("UP_PRIVATE", "up_private_tmp")
PAR = dict(alpha=0.05, minsplit=20, minbucket=7, maxdepth=2, tau=0.5)
# test cohort -> training cohorts (same definitions as in up_r3.py)
DESIGNS = {"rolling": {c: range(2010, c - 3) for c in (2017, 2018, 2019)},
           "retrospective": {"2017-2019": range(2010, 2017)}}

def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(PRIV, exist_ok=True)
    st, co, su = up_case.load(DATA)
    X, y, last, ys = up_case.state_tables(st, co, su)
    par = tcdt.Params(**PAR)
    rows, grids = [], []
    for design, spec in DESIGNS.items():
        for test_c, train_c in spec.items():
            t0 = time.time()
            tr = st.index[st.cohort.isin(list(train_c))]
            te = st.index[st.cohort >= 2017] if design == "retrospective" else st.index[st.cohort == test_c]
            out, pr, grid, root = tcdt.run_tpt(X, y, tr, te, par, return_predictions=True, seed=0)
            rt = time.time() - t0
            rows.append(out.assign(design=design, test_cohort=str(test_c), n_train=len(tr), n_test=len(te), runtime_s=round(rt, 1)))
            grids.append(grid.assign(design=design, test_cohort=str(test_c)))
            for m, p in pr.items():
                p.to_csv(f"{PRIV}/pred_{design}_{test_c}_{m}.csv")
            print(design, test_c, out[["model", "accuracy", "gamma", "ccp_alpha", "splits"]].to_dict("records"), f"{rt:.1f}s")
    pd.concat(rows, ignore_index=True).to_csv(f"{OUT}/up_r3_tpt_metrics.csv", index=False)
    pd.concat(grids, ignore_index=True).to_csv(f"{OUT}/up_r3_tpt_grid.csv", index=False)

if __name__ == "__main__":
    main()
