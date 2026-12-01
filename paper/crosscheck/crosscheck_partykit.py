"""Cross-check of the conditional-inference splits in tcdt.py against partykit::ctree.

Usage (from the package folder):
    python crosscheck/crosscheck_partykit.py export     # writes the 40 data sets and the Python splits
    Rscript crosscheck/crosscheck_partykit.R            # fits partykit::ctree on the same data
    python crosscheck/crosscheck_partykit.py compare    # writes python_vs_partykit.csv

The check needs R with the partykit package and is therefore not part of the notebook.
The recorded outcome (partykit 1.2.29) is python_vs_partykit.csv in this folder.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import tcdt  # noqa: E402

DATA = os.path.join(HERE, "data")
PAR = tcdt.Params(alpha=0.05, minsplit=20, minbucket=7, maxdepth=3)


def python_splits(X, y):
    """(variable, left size, right size) of every split, in pre-order."""
    root = tcdt.grow(X, y, 0, PAR, tcdt._Counter())
    out = []

    def visit(node):
        if node.kind == "split":
            out.append((node.feature, int(node.left.n), int(node.right.n)))
            visit(node.left)
            visit(node.right)

    visit(root)
    return out


def export():
    os.makedirs(DATA, exist_ok=True)
    py = {}
    for s in range(20):
        # binary task states of the second decision time, horizon target
        Xs, y, _, _ = tcdt.simulate(n=400, seed=100 + s)
        d = Xs[1].copy()
        d["y"] = y.loc[d.index].to_numpy()
        d.to_csv(os.path.join(DATA, f"bin_{s}.csv"), index=False)
        py[f"bin_{s}"] = python_splits(d.drop(columns="y"), d["y"].to_numpy(int))
        # continuous covariates, one of them with ties, and a non-linear signal
        rng = np.random.default_rng(500 + s)
        z = pd.DataFrame(rng.normal(size=(300, 6)), columns=[f"z{j}" for j in range(6)])
        z["z5"] = np.round(z["z5"])
        eta = 1.2 * (z.z0 > 0.3) + 0.9 * (z.z1 < -0.2) * (z.z0 <= 0.3) + 0.5 * z.z5 - 0.6
        z["y"] = (rng.random(300) < 1 / (1 + np.exp(-eta))).astype(int)
        z.to_csv(os.path.join(DATA, f"num_{s}.csv"), index=False)
        py[f"num_{s}"] = python_splits(z.drop(columns="y"), z["y"].to_numpy(int))
    with open(os.path.join(HERE, "python_structure.json"), "w") as fh:
        json.dump(py, fh)
    print("data sets:", len(py), "| splits found by the Python implementation:", sum(len(v) for v in py.values()))


def compare():
    r = pd.read_csv(os.path.join(HERE, "partykit_structure.csv")).fillna("")
    py = json.load(open(os.path.join(HERE, "python_structure.json")))
    rows = []
    for _, row in r.iterrows():
        mine = ";".join(f"{f}|{a}|{b}" for f, a, b in py[row["name"]])
        rows.append({"name": row["name"], "same": mine == row["structure"], "python": mine, "partykit": row["structure"]})
    cmp = pd.DataFrame(rows)
    cmp.to_csv(os.path.join(HERE, "python_vs_partykit.csv"), index=False)
    print("data sets compared:", len(cmp), "| identical trees:", int(cmp.same.sum()),
          "| splits compared:", sum(len(v) for v in py.values()))
    return cmp


if __name__ == "__main__":
    {"export": export, "compare": compare}[sys.argv[1] if len(sys.argv) > 1 else "export"]()
