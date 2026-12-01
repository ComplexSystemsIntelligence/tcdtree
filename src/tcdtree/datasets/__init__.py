"""Data sets: the synthetic processes, the PBC and OULAD data of the paper, and a toy example."""
from __future__ import annotations

import pandas as pd

from ..data import StagedData
from ._fetch import data_home, fetch
from .oulad import OULAD_FEATURES, OULAD_TIMES, load_oulad
from .pbc import PBC_FEATURES, PBC_LABELS, PBC_TIMES, load_pbcseq, load_pbcseq_table
from .synthetic import make_key_task_process, make_path_process, simulate, simulate_paths

__all__ = [
    "data_home", "fetch", "load_toy", "make_key_task_process", "make_path_process", "simulate", "simulate_paths",
    "load_pbcseq", "load_pbcseq_table", "load_oulad", "PBC_FEATURES", "PBC_LABELS", "PBC_TIMES",
    "OULAD_FEATURES", "OULAD_TIMES",
]


def load_toy() -> StagedData:
    """Three students and two courses (Table 2 of the paper).

    The value 1 marks a course that is not completed.  Student 3 leaves after the
    first semester and has no state vector at ``t_2``.
    """
    X1 = pd.DataFrame({"course A": [1.0, 0.0, 1.0]}, index=pd.Index([1, 2, 3], name="id"))
    X2 = pd.DataFrame({"course A": [0.0, 0.0], "course B": [0.0, 1.0]}, index=pd.Index([1, 2], name="id"))
    y = pd.Series([0, 1, 1], index=pd.Index([1, 2, 3], name="id"))
    return StagedData([X1, X2], y, times=[1, 2], name="toy example",
                      description="three students, two courses; 1 = course not completed")
