"""tcdt.py -- the module interface of the paper scripts, backed by the tcdtree package.

The analysis scripts in this folder were written against one module, ``tcdt``.
This shim exposes the same names from the installed package (``pip install
tcdtree``), so the scripts run unchanged and every number of the paper is
computed by the published package.

Two scripts (``oulad_analysis.py``, ``oulad_r3.py``) temporarily replace
``tcdt.retrospective_table`` by a table computed from the raw logs.  The
wrappers below pass such a replacement on to the package explicitly.
"""
from tcdtree.compat import *  # noqa: F401,F403
from tcdtree import data as _data
from tcdtree import policies as _pol
from tcdtree import tpt as _tpt


def _retro():
    rt = globals()["retrospective_table"]
    return None if rt is _data.retrospective_table else rt


def run_policies(*args, **kw):
    kw.setdefault("retrospective", _retro())
    return _pol.run_policies(*args, **kw)


def repeated_cv(*args, **kw):
    kw.setdefault("retrospective", _retro())
    return _pol.repeated_cv(*args, **kw)


def choose_tau_for_capacity(*args, **kw):
    kw.setdefault("retrospective", _retro())
    return _pol.choose_tau_for_capacity(*args, **kw)


def predict_online_wide(root, X, tau=0.5, time_of=time_of_retrospective, fill_new=1.0):  # noqa: F405
    return _pol.predict_online_wide(root, X, tau, time_of, fill_new, retrospective=_retro())


def run_tpt(*args, **kw):
    kw.setdefault("retrospective", _retro())
    return _tpt.run_tpt(*args, **kw)
