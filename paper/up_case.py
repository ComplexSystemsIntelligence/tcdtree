
"""up_case.py -- state tables of the University of Pannonia case study from the pseudonymised tables."""
import numpy as np, pandas as pd

def load(folder="up_data"):
    st = pd.read_csv(f"{folder}/up_students.csv").set_index("pid")
    co = pd.read_csv(f"{folder}/up_courses.csv")
    su = pd.read_csv(f"{folder}/up_subjects.csv")
    return st, co, su

def state_tables(st, co, su, K=4, encoding="completed", horizon_col="dropout_within_8_semesters"):
    """X[k-1]: one row per student with at least k active semesters; one column per course scheduled for
    semesters 1..k; value 1 = course not completed by the end of the k-th active semester, 0 = completed.
    encoding="completed+failed" adds a column '<course>_failed' = registered by then but not completed."""
    comp = co.pivot(index="pid", columns="subject", values="first_completed_sem").reindex(st.index)
    regd = co.pivot(index="pid", columns="subject", values="first_registered_sem").reindex(st.index)
    X = []
    for k in range(1, K + 1):
        cols = list(su.loc[su.curriculum_semester <= k, "subject"])
        at_risk = st.index[st.active_semesters >= k]
        open_ = (~(comp.loc[at_risk, cols] <= k)).astype(float)
        if encoding == "completed+failed":
            failed = ((regd.loc[at_risk, cols] <= k) & ~(comp.loc[at_risk, cols] <= k)).astype(float).add_suffix("_failed")
            open_ = pd.concat([open_, failed], axis=1)
        X.append(open_)
    y = st[horizon_col].astype(int)
    last = st.active_semesters.clip(upper=K)
    # hazard targets: leaves the programme without a degree right after the k-th active semester
    y_stage = [((st.dropout == 1) & (st.active_semesters == k)).astype(int).loc[X[k - 1].index] for k in range(1, K + 1)]
    return X, y, last, y_stage
