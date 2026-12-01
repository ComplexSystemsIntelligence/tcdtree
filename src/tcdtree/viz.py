"""Matplotlib figures: the staged tree, the fate of the events, risk sets and survival paths.

The palette follows the paper: a sequential blue scale for alarms (the darker,
the earlier), vermilion for alarms that come too late and light grey for
events that are never flagged.  Colour is never the only carrier of meaning:
cells also carry their action as text and deferral is drawn dashed.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from .policies import POLICY_LABELS

__all__ = ["PALETTE", "STAGE_COLORS", "plot_tree", "plot_fate", "plot_risk_sets", "plot_survival_paths",
           "plot_operating_curve"]

#: Stage colours of alarm cells (darker = earlier), as in the paper.
STAGE_COLORS = ["#08306B", "#2171B5", "#6BAED6", "#C6DBEF", "#DEEBF7", "#F7FBFF"]
PALETTE = {"timely": "#0072B2", "late": "#D55E00", "never": "#E6E6E6", "band": "#F4F4F4", "grey": "#D9D9D9",
           "brand": "#285780", "green": "#009E73"}


def _style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "ps.fonttype": 42})


def plot_tree(model, ax=None, names: Optional[Dict[str, str]] = None, stage_titles: Optional[Sequence[str]] = None,
              col_width: float = 1.9, row_height: float = 0.62, fontsize: float = 7.0, show_p: bool = False,
              binary_labels: bool = True):
    """Draw a fitted staged tree.

    Time runs from left to right, one shaded band per decision time.  Split
    nodes show the variable; branches are labelled with the test (``yes``/``no``
    for 0/1 variables when ``binary_labels``).  Cells show their action, the
    number of training objects and their risk; alarm cells are shaded by
    decision time, deferring cells are dashed, cells without an alarm are white.
    In hazard mode cells are shaded by their hazard.

    Returns the matplotlib Axes.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle

    from .tikz import _as_dict, layout
    names = names if names is not None else (getattr(model, "names_", {}) or {})
    root = _as_dict(model)
    pos, start, dis = layout(root)
    hazard = getattr(model, "mode", "warning") == "hazard"
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ncol, nrow = max(xs) + 1, max(ys) - min(ys) + 1
    if ax is None:
        fig, ax = plt.subplots(figsize=(max(4.0, ncol * col_width * 0.95), max(2.2, nrow * row_height + 0.9)))
    X = lambda c: c * col_width  # noqa: E731
    Y = lambda y: y * row_height  # noqa: E731
    top, bot = Y(max(ys)) + 0.7, Y(min(ys)) - 0.45
    times = getattr(model, "times_", None)
    for i, k in enumerate(sorted(start)):
        x0 = X(start[k]) - 0.5 * col_width
        x1 = X(start[k] + dis[k]) + 0.5 * col_width
        if i % 2 == 0:
            ax.add_patch(Rectangle((x0, bot), x1 - x0, top - bot + 0.3, color=PALETTE["band"], zorder=0, lw=0))
        if stage_titles is not None:
            title = stage_titles[i]
        elif times is not None and len(times) >= k:
            title = f"decision time $t_{k}$ = {times[k - 1]:g}"
        else:
            title = f"decision time $t_{k}$"
        ax.text(0.5 * (x0 + x1), top + 0.12, title, ha="center", va="bottom", fontsize=fontsize + 0.5,
                fontweight="bold")
    w, h = col_width * 0.80, row_height * 0.78
    bbox = {}

    def box(c, y, text, fc, ec="black", ls="-", tc="black", rounded=True):
        x0, y0 = X(c) - w / 2, Y(y) - h / 2
        style = "round,pad=0.02,rounding_size=0.06" if rounded else "square,pad=0.02"
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=style, fc=fc, ec=ec, ls=ls, lw=0.7, zorder=2))
        ax.text(X(c), Y(y), text, ha="center", va="center", fontsize=fontsize, color=tc, zorder=3, linespacing=1.15)

    hz = [n["risk"] for n in _iter_dict(root) if n["kind"] == "leaf" and n["risk"] is not None]
    hmax = max(hz) if hz else 1.0
    cmap = plt.get_cmap("Blues")

    def emit(nd, parent=None, lab=None):
        c, y = pos[nd["id"]]
        bbox[nd["id"]] = (c, y)
        if nd["kind"] == "split":
            name = names.get(nd["feature"], nd["feature"])
            txt = f"{name}\nn={nd['n']}" + (f", p={nd['p_adj']:.1g}" if show_p and nd.get("p_adj") is not None else "")
            box(c, y, txt, "white")
            thr = nd["threshold"]
            binary = binary_labels and abs(thr - 0.5) < 1e-9
            emit(nd["left"], nd["id"], "= 0" if binary else f"≤ {thr:.3g}")
            emit(nd["right"], nd["id"], "= 1" if binary else f"> {thr:.3g}")
        else:
            r = nd["risk"]
            pct = "--" if r is None else (f"h={r:.3f}" if hazard else f"{100 * r:.0f}%")
            if hazard:
                fc = cmap(0.15 + 0.75 * (r or 0) / (hmax or 1))
                tc = "white" if (r or 0) / (hmax or 1) > 0.6 else "black"
                box(c, y, f"n={nd['n']}\n{pct}", fc, tc=tc, rounded=False,
                    ls="--" if nd.get("cont") is not None else "-")
            elif nd["action"] == "flag":
                k = nd["stage"]
                fc = STAGE_COLORS[min(k, 6) - 1]
                box(c, y, f"ALARM\nn={nd['n']}, {pct}", fc, tc="white" if k <= 2 else "black", rounded=False)
            elif nd["action"] == "clear":
                box(c, y, f"no alarm\nn={nd['n']}, {pct}", "white", rounded=False)
            else:
                box(c, y, f"defer\nn={nd['n']}, {pct}", "white", ls="--", rounded=False)
            if nd.get("cont") is not None:
                emit(nd["cont"], nd["id"], "")
        if parent is not None:
            pc, py = bbox[parent]
            xa, ya = X(pc) + w / 2, Y(py)
            xb, yb = X(c) - w / 2, Y(y)
            if abs(py - y) < 1e-9:
                ax.annotate("", (xb, yb), (xa, ya), arrowprops=dict(arrowstyle="-|>", lw=0.7, ls="--",
                                                                     shrinkA=0, shrinkB=0, mutation_scale=7), zorder=1)
            else:
                xm = xa + 0.08
                ax.plot([xa, xm, xm], [ya, ya, yb], color="black", lw=0.7, zorder=1)
                ax.annotate("", (xb, yb), (xm, yb), arrowprops=dict(arrowstyle="-|>", lw=0.7, shrinkA=0, shrinkB=0,
                                                                     mutation_scale=7), zorder=1)
                ax.text(0.5 * (xm + xb), yb + 0.03, lab, ha="center", va="bottom", fontsize=fontsize - 0.8,
                        zorder=3, bbox=dict(fc="white", ec="none", pad=0.4))

    emit(root)
    ax.set_xlim(X(0) - 0.55 * col_width, X(max(xs)) + 0.55 * col_width)
    ax.set_ylim(bot - 0.05, top + 0.5)
    ax.set_axis_off()
    return ax


def _iter_dict(nd):
    if nd is None:
        return
    yield nd
    if nd["kind"] == "split":
        yield from _iter_dict(nd["left"])
        yield from _iter_dict(nd["right"])
    else:
        yield from _iter_dict(nd.get("cont"))


def plot_fate(results: pd.DataFrame, ax=None, order: Optional[Sequence[str]] = None, labels: Optional[Dict] = None,
              title: Optional[str] = None, show_accuracy: bool = True):
    """Fate of the true events under each policy.

    ``results`` is the output of :func:`~tcdtree.run_policies` (or any table with
    ``model``, ``timely_sensitivity``, ``sensitivity`` and ``accuracy``).  Bars
    split the events into those flagged while the object was at risk, those
    flagged only after it had left, and those never flagged; the accuracy is
    printed on the right.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    _style()
    df = results.set_index("model") if "model" in results.columns else results
    order = list(order) if order is not None else [m for m in POLICY_LABELS if m in df.index] + \
        [m for m in df.index if m not in POLICY_LABELS]
    labels = {**POLICY_LABELS, **(labels or {})}
    if ax is None:
        fig, ax = plt.subplots(figsize=(5.2, 0.32 * len(order) + 0.9))
    y = np.arange(len(order))[::-1]
    for yy, m in zip(y, order):
        r = df.loc[m]
        timely, sens = float(r["timely_sensitivity"]), float(r["sensitivity"])
        ax.barh(yy, timely, color=PALETTE["timely"], height=0.7)
        ax.barh(yy, sens - timely, left=timely, color=PALETTE["late"], height=0.7)
        ax.barh(yy, 1 - sens, left=sens, color=PALETTE["never"], height=0.7)
        if show_accuracy and "accuracy" in r:
            ax.text(1.03, yy, f"{float(r['accuracy']):.2f}", va="center", fontsize=7)
    ax.set_yticks(y)
    ax.set_yticklabels([labels.get(m, m) for m in order], fontsize=7)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of true events")
    ax.tick_params(axis="y", length=0)
    if show_accuracy:
        ax.text(1.02, 1.01, "accuracy", transform=ax.transAxes, fontsize=6.5, color="#555555")
    if title:
        ax.set_title(title, loc="left", fontsize=8)
    ax.legend([Patch(color=PALETTE["timely"]), Patch(color=PALETTE["late"]), Patch(color=PALETTE["never"])],
              ["flagged while at risk", "flagged after leaving", "never flagged"], loc="upper center",
              bbox_to_anchor=(0.5, -0.18 if len(order) > 6 else -0.3), ncol=3, frameon=False, fontsize=6.5)
    return ax


def plot_risk_sets(data, ax=None):
    """Objects at risk, events among them and departures at every decision time."""
    import matplotlib.pyplot as plt
    _style()
    s = data.summary()
    if ax is None:
        fig, ax = plt.subplots(figsize=(4.6, 2.8))
    x = np.arange(len(s))
    ax.bar(x, s["at risk"], color=PALETTE["brand"], width=0.6, label="at risk")
    if "events among at risk" in s:
        ax.bar(x, s["events among at risk"], color=PALETTE["late"], width=0.36, label="of whom with the event")
    ax.set_xticks(x)
    ax.set_xticklabels([f"$t_{k + 1}$" + ("" if data.times is None else f"\n{data.times[k]:g}") for k in x])
    ax.set_ylabel("objects")
    ax.legend(frameon=False, fontsize=7)
    return ax


def plot_survival_paths(model, data, ax=None, top: int = 12, label_rules: bool = False):
    """Hazard mode: estimated survival along every path of the hazard tree.

    Each line is the product of one minus the cell hazards of a group of objects
    that followed the same path; the width grows with the number of training
    objects in the last cell.
    """
    import matplotlib.pyplot as plt
    _style()
    if model.mode != "hazard":
        raise ValueError("survival paths need a tree fitted in hazard mode")
    paths = []

    def rec(nd, surv, conds):
        if nd.kind == "split":
            rec(nd.left, surv, conds + [f"{nd.feature}<={nd.threshold:.3g}"])
            rec(nd.right, surv, conds + [f"{nd.feature}>{nd.threshold:.3g}"])
            return
        s = surv + [surv[-1] * (1.0 - nd.risk)]
        if nd.cont is None:
            paths.append((s, nd.n, conds))
        else:
            rec(nd.cont, s, conds)

    rec(model.root, [1.0], [])
    paths = sorted(paths, key=lambda p: -p[1])[:top]
    if ax is None:
        fig, ax = plt.subplots(figsize=(4.8, 3.2))
    times = list(data.times) if data.times is not None else list(range(1, model.K + 1))
    if len(times) == model.K and data.interval_length is not None:
        grid = list(times) + [times[-1] + data.interval_length[-1]]
    else:
        grid = list(range(model.K + 1))
    nmax = max(p[1] for p in paths) if paths else 1
    cmap = plt.get_cmap("viridis")
    for i, (s, n, conds) in enumerate(paths):
        ax.step(grid[:len(s)], s, where="post", lw=0.6 + 2.2 * n / nmax, color=cmap(i / max(1, len(paths) - 1)),
                label=(" & ".join(conds[-2:]) if label_rules else None))
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("time")
    ax.set_ylabel("estimated survival")
    if label_rules:
        ax.legend(fontsize=6, frameon=False)
    return ax


def plot_operating_curve(curves: Dict[str, pd.DataFrame], ax=None, x: str = "alarms", y: str = "timely_sensitivity"):
    """Timely sensitivity against the alarm workload for several policies."""
    import matplotlib.pyplot as plt
    _style()
    if ax is None:
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for name, df in curves.items():
        ax.plot(df[x], df[y], marker="o", ms=3, lw=1.2, label=POLICY_LABELS.get(name, name))
    ax.set_xlabel("alarm workload (share flagged)")
    ax.set_ylabel("timely sensitivity")
    ax.legend(frameon=False, fontsize=7)
    return ax
