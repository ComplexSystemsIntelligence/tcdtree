"""Command line: ``tcdtree info | demo | reproduce | dashboard``."""
from __future__ import annotations

import argparse
import os
import sys


def _info(_args):
    import numpy
    import pandas
    import scipy
    import sklearn

    import tcdtree
    print(f"tcdtree {tcdtree.__version__}  (numpy {numpy.__version__}, pandas {pandas.__version__}, "
          f"scipy {scipy.__version__}, scikit-learn {sklearn.__version__})")
    print("Documentation: https://complexsystemsintelligence.github.io/tcdtree")
    print(f"Data folder:   {tcdtree.datasets.data_home()}")


def _demo(args):
    import tcdtree as tc
    data = tc.datasets.make_key_task_process(n=args.n, seed=args.seed)
    train, test = data.train_test_split(0.5, seed=args.seed)
    model = tc.TCDT(maxdepth=args.maxdepth).fit(data.subset(train))
    print(data)
    print("\nThe fitted temporally consistent decision tree:\n")
    print(model.to_text())
    print("\nPolicies on the test objects (timely = alarm while the object is still at risk):\n")
    print(tc.compare_policies(data, train, test).to_string(float_format="{:.3f}".format))


def _reproduce(args):
    from .reproduce import reproduce
    which = args.which or ["synthetic", "pbc"]
    reproduce(which=which, reps=args.reps, repeats=args.repeats, n_jobs=args.jobs, oulad_path=args.oulad)


def _dashboard(args):
    try:
        import streamlit  # noqa: F401
    except ImportError:
        sys.exit("The dashboard needs streamlit:  pip install 'tcdtree[dashboard]'")
    from streamlit.web import cli as stcli
    app = os.path.join(os.path.dirname(__file__), "dashboard.py")
    sys.argv = ["streamlit", "run", app, "--server.headless", "false"] + (args.extra or [])
    sys.exit(stcli.main())


def main(argv=None):
    p = argparse.ArgumentParser(prog="tcdtree", description="Temporally consistent decision trees")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("info", help="versions and folders").set_defaults(fn=_info)
    d = sub.add_parser("demo", help="fit a tree on the synthetic key-task process")
    d.add_argument("--n", type=int, default=2000)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--maxdepth", type=int, default=1)
    d.set_defaults(fn=_demo)
    r = sub.add_parser("reproduce", help="recompute the main tables of the paper")
    r.add_argument("which", nargs="*", choices=["synthetic", "pbc", "oulad"])
    r.add_argument("--reps", type=int, default=100, help="replicates of the synthetic process (paper: 100)")
    r.add_argument("--repeats", type=int, default=50, help="cross-validation repeats on PBC (paper: 50)")
    r.add_argument("--jobs", type=int, default=-1, help="worker processes")
    r.add_argument("--oulad", default=None, help="local copy of the OULAD archive")
    r.set_defaults(fn=_reproduce)
    s = sub.add_parser("dashboard", help="start the interactive dashboard (streamlit)")
    s.add_argument("extra", nargs="*")
    s.set_defaults(fn=_dashboard)
    args = p.parse_args(argv)
    if not getattr(args, "fn", None):
        p.print_help()
        return 0
    args.fn(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
