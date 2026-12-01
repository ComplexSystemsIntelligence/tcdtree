"""Generate docs/api/*.rst (autosummary stubs) from the public API of every module."""

from __future__ import annotations

import importlib
import inspect
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent / "api"
ROOT.mkdir(exist_ok=True)

SECTIONS = [
    ("tcdtree.tree", "The staged tree",
     "The temporally consistent decision tree (warning and hazard mode), the single trees of the cascades, "
     "cascades of risk scores and serialisation."),
    ("tcdtree.ctree", "Conditional-inference growth",
     "Split statistics, cut points, log-rank scores, Kaplan-Meier period hazards, nodes and parameters."),
    ("tcdtree.data", "Staged data",
     "State tables of a shrinking risk set (from tables, wide tables or event logs), retrospective and "
     "person-period tables, discrete-time events, imputation."),
    ("tcdtree.policies", "Policies and protocol",
     "The panel of early-warning policies, repeated cross-validation, online application of retrospective trees, "
     "thresholds for a target workload."),
    ("tcdtree.metrics", "Measures",
     "Classification and timing measures, calendar lead, workload, event fate, interval Brier score, concordance, "
     "Kaplan-Meier."),
    ("tcdtree.evaluation", "Resampling", "Clustered bootstrap, percentile intervals, paired differences, operating curves."),
    ("tcdtree.hazard", "Hazard mode", "One-period hazards of four models and their scores; the life table."),
    ("tcdtree.structure", "Structure of a policy",
     "Temporal consistency index, relevant splits, rules and paths, the size of an expanded cascade."),
    ("tcdtree.datasets", "Data sets", "Synthetic processes, PBC, OULAD and the toy example of the paper."),
    ("tcdtree.viz", "Figures", "Staged trees, fate of the events, risk sets, survival paths, operating curves."),
    ("tcdtree.tikz", "TikZ export", "Staged trees as TikZ pictures in the style of the paper."),
    ("tcdtree.tpt", "Time-penalised tree", "Wrapper of the time-penalised tree of scikit-longitudinal."),
    ("tcdtree.reproduce", "Reproduction", "The main tables of the paper against the published values."),
]


def kind(obj):
    if inspect.isclass(obj):
        return "class"
    if callable(obj):
        return "function"
    return "data"


def main():
    index = ["API reference", "=" * 13, "",
             "The public API of ``tcdtree`` by module. State tables are lists of pandas DataFrames, "
             "``X[k-1]`` holding one row per object at risk at the decision time ``t_k`` (index = object id), "
             "or a :class:`~tcdtree.StagedData`. The most common names are also available at the top level "
             "(``tcdtree.TCDT``, ``tcdtree.run_policies``, ...).", "",
             ".. toctree::", "   :maxdepth: 1", ""]
    for modname, title, blurb in SECTIONS:
        mod = importlib.import_module(modname)
        names = list(getattr(mod, "__all__", []))
        classes = [n for n in names if kind(getattr(mod, n)) == "class"]
        funcs = [n for n in names if kind(getattr(mod, n)) == "function"]
        data = [n for n in names if kind(getattr(mod, n)) == "data"]
        slug = modname.split(".")[-1]
        lines = [f"{title}", "=" * len(title), "", f".. currentmodule:: {modname}", "",
                 f".. automodule:: {modname}", "   :no-members:", "", blurb, ""]
        for heading, items, tmpl in [("Classes", classes, "autosummary/class.rst"),
                                     ("Functions", funcs, "autosummary/function.rst"), ("Constants", data, None)]:
            if not items:
                continue
            lines += [heading, "-" * len(heading), "", ".. autosummary::", "   :toctree: generated/"]
            if tmpl:
                lines.append(f"   :template: {tmpl}")
            lines.append("")
            lines += [f"   {n}" for n in items]
            lines.append("")
        (ROOT / f"{slug}.rst").write_text("\n".join(lines))
        index.append(f"   {slug}")
    (ROOT / "index.rst").write_text("\n".join(index) + "\n")
    print("api pages written")


if __name__ == "__main__":
    main()
