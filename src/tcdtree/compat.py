"""The module interface of the paper's reproduction scripts (``import tcdt``).

The analysis scripts of the paper were written against a single module
``tcdt.py``.  This module exposes the same names, backed by the package, so
that the scripts in ``paper/`` run unchanged through a two-line shim
(``from tcdtree.compat import *``).  The functions are the package functions;
nothing is reimplemented here.
"""
from .ctree import (CLEAR, DEFER, FLAG, Node, Params, _Counter, assign, association_tests, best_cut, grow,  # noqa: F401
                    km_interval_hazard, leaves, logrank_scores, route)
from .data import (_stage_rows, landmark_person_period, last_stage_of, person_period, retrospective_table,  # noqa: F401
                   stage_events, subset, time_of_retrospective)
from .datasets.synthetic import simulate  # noqa: F401
from .hazard import hazard_predictions  # noqa: F401
from .metrics import (alarm_rate, classification_metrics, interval_brier, lead_time_metrics,  # noqa: F401
                      timeliness_metrics)
from .policies import (EXTRA_COLUMNS, choose_tau_for_capacity, horizon_risk_from_hazard_tree,  # noqa: F401
                       landmark_horizon_risk, predict_online_wide, repeated_cv, run_policies)
from .structure import (_summarise_paths, decision_signature, questions_to_leaf, relevant_splits,  # noqa: F401
                        structure_cascade, structure_tcdt, tci)
from .structure import iter_splits as _iter_splits  # noqa: F401
from .structure import rule_paths as _rule_paths_tcdt  # noqa: F401
from .tpt import fit_tpt, run_tpt, sklearn_tree_to_node, tpt_features_group  # noqa: F401
from .tree import TCDT, SingleTree, cascade_predict, tree_to_dict  # noqa: F401

__all__ = [n for n in dir() if not n.startswith("__")]
