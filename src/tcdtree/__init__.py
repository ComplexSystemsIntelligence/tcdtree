"""tcdtree: temporally consistent decision trees for early warning and hazard
estimation on shrinking risk sets.

A temporally consistent decision tree (TCDT) is a single staged tree whose
stages follow the decision times of a process that is still unfolding.  The
splits of a stage test only what is known at its decision time, its subtrees
are learned from the objects that are still undecided and at risk, and its
cells raise the alarm, defer the decision or clear the object.  In hazard mode
the same tree, with log-rank splits and Kaplan-Meier cells, is a discrete-time
survival model for censored follow-up that reduces to the Kaplan-Meier
estimator without splits.

The package also implements the evaluation protocol of the accompanying paper
(timely and ahead sensitivity, calendar lead, matched alarm workloads, labels
known at deployment), the reference policies (tree, logistic and forest
cascades, landmark survival trees, trees fitted in retrospect and applied at
the end of the window or online), the data sets and the reproduction of the
published results on the public data.

Reference: L. Gadár, J. Abonyi, Temporally consistent decision trees for early
warning and hazard estimation on shrinking risk sets.
"""
from . import datasets
from .ctree import CLEAR, DEFER, FLAG, Node, Params
from .data import StagedData, impute_median, last_stage_of, person_period, retrospective_table, stage_events, subset
from .evaluation import bootstrap_metrics, bootstrap_weights, paired_differences, percentile_interval
from .hazard import hazard_predictions, life_table, score_hazards
from .metrics import (
    alarm_rate,
    classification_metrics,
    concordance_index,
    event_fate,
    interval_brier,
    kaplan_meier,
    lead_time_metrics,
    timeliness_metrics,
)
from .policies import (
    POLICIES,
    POLICY_LABELS,
    TIME_RESPECTING,
    choose_tau_for_capacity,
    compare_policies,
    predict_online_wide,
    repeated_cv,
    run_policies,
)
from .structure import relevant_splits, structure_cascade, structure_tcdt, tci
from .tree import TCDT, SingleTree, cascade_predict, tree_to_dict

__version__ = "1.0"

#: Alias with a scikit-learn flavoured name.
TemporallyConsistentTree = TCDT

__all__ = [
    "TCDT", "TemporallyConsistentTree", "SingleTree", "Params", "Node", "FLAG", "DEFER", "CLEAR", "StagedData",
    "cascade_predict", "tree_to_dict", "run_policies", "repeated_cv", "compare_policies", "predict_online_wide",
    "choose_tau_for_capacity", "POLICIES", "POLICY_LABELS", "TIME_RESPECTING", "hazard_predictions",
    "score_hazards", "life_table", "classification_metrics", "timeliness_metrics", "lead_time_metrics",
    "alarm_rate", "event_fate", "interval_brier", "concordance_index", "kaplan_meier", "tci",
    "relevant_splits", "structure_tcdt", "structure_cascade", "bootstrap_weights", "bootstrap_metrics",
    "paired_differences", "percentile_interval", "subset", "last_stage_of", "retrospective_table",
    "person_period", "stage_events", "impute_median", "datasets", "__version__",
]
