"""TikZ drawing of a fitted staged tree, as in the figures of the paper.

Time runs from left to right with one shaded band per decision time; split
nodes ask whether a variable is below a threshold, dashed cells defer the
decision, shaded cells raise the alarm (the darker, the earlier) and white
cells end without an alarm.  Connectors are strictly horizontal or vertical.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

__all__ = ["tree_to_tikz", "PREAMBLE_COLORS", "layout"]

STAGE_FILL = ["tcdtS1", "tcdtS2", "tcdtS3", "tcdtS4", "tcdtS5", "tcdtS6"]
#: Colour definitions used by the pictures (add them to the LaTeX preamble).
PREAMBLE_COLORS = r"""
\definecolor{tcdtS1}{HTML}{08306B}\definecolor{tcdtS2}{HTML}{2171B5}\definecolor{tcdtS3}{HTML}{6BAED6}
\definecolor{tcdtS4}{HTML}{C6DBEF}\definecolor{tcdtS5}{HTML}{DEEBF7}\definecolor{tcdtS6}{HTML}{F7FBFF}
\definecolor{tcdtLate}{HTML}{D95F02}\definecolor{tcdtGrey}{HTML}{D9D9D9}\definecolor{tcdtBand}{HTML}{F4F4F4}
"""


def _as_dict(tree):
    if isinstance(tree, dict):
        return tree
    from .tree import tree_to_dict
    root = getattr(tree, "root", tree)
    return tree_to_dict(root)


def layout(root: dict):
    """Column and row of every node of a tree dictionary.

    Within a stage, depth ``d`` sits at column offset ``d``; the cells of a stage
    share the stage's last column; the next stage starts one column later.
    Returns ``(positions, first column of each stage, split levels of each stage)``.
    """
    depth_in_stage: Dict[int, int] = {}

    def scan(nd, d):
        if nd is None:
            return
        k = nd["stage"]
        if nd["kind"] == "split":
            depth_in_stage[k] = max(depth_in_stage.get(k, 0), d + 1)
            scan(nd["left"], d + 1)
            scan(nd["right"], d + 1)
        else:
            depth_in_stage.setdefault(k, 0)
            scan(nd.get("cont"), 0)

    scan(root, 0)
    stages = sorted(depth_in_stage)
    start, col = {}, 0
    for k in stages:
        start[k] = col
        col += depth_in_stage[k] + 1          # split columns + one cell column
    pos, counter = {}, [0]

    def place(nd, d):
        k = nd["stage"]
        if nd["kind"] == "split":
            yl, yr = place(nd["left"], d + 1), place(nd["right"], d + 1)
            y = 0.5 * (yl + yr)
            pos[nd["id"]] = (start[k] + d, y)
        else:
            if nd.get("cont") is not None:
                y = place(nd["cont"], 0)
            else:
                y = -counter[0]
                counter[0] += 1
            pos[nd["id"]] = (start[k] + depth_in_stage[k], y)
        return y

    place(root, 0)
    return pos, start, depth_in_stage


def _tex_escape(s: str) -> str:
    return (s.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%")
            .replace("&", r"\&").replace("#", r"\#"))


def tree_to_tikz(tree, names: Optional[Dict[str, str]] = None, feature_label: Callable[[str], str] = None,
                 branch_labels: Callable[[str, float], tuple] = None, stage_titles: Optional[List[str]] = None,
                 dx: float = 2.4, dy: float = 0.8, scale: float = 1.0,
                 font: str = r"\linespread{1}\fontsize{7}{8}\selectfont",
                 lab_font: str = r"\linespread{1}\fontsize{6}{7}\selectfont",
                 title_font: str = r"\linespread{1}\fontsize{8}{9}\selectfont\bfseries", split_width: float = 1.6,
                 leaf_width: float = 1.5, leaf_lines: int = 2, sep: str = "2pt", standalone: bool = False) -> str:
    """TikZ picture of a fitted :class:`~tcdtree.TCDT` (or of its dictionary).

    Parameters
    ----------
    names : dict, optional
        Readable variable names (escaped for LaTeX).
    feature_label : callable, optional
        Text of a split node from the variable name (overrides ``names``).
    branch_labels : callable, optional
        ``(variable, threshold) -> (label of the left branch, label of the right branch)``.
    stage_titles : list of str, optional
        Band titles (default ``$t_k$``).
    dx, dy : float
        Column and row pitch in cm; fonts are given in final print size, so the
        picture is meant to be included without rescaling.
    standalone : bool
        Return a complete ``standalone`` LaTeX document (with the colours).
    """
    if names is None:
        names = getattr(tree, "names_", {}) or {}
    root = _as_dict(tree)
    feature_label = feature_label or (lambda f: _tex_escape(names.get(f, f)))
    branch_labels = branch_labels or (lambda f, thr: (rf"$\leq {thr:g}$", rf"$> {thr:g}$"))
    pos, start, dis = layout(root)
    X = lambda c: c * dx  # noqa: E731
    Y = lambda y: y * dy  # noqa: E731
    out = [rf"\begin{{tikzpicture}}[scale={scale}, every node/.style={{font={font}}},",
           rf"  split/.style={{draw, rounded corners=2pt, fill=white, align=center, inner sep={sep}, text width={split_width}cm}},",
           rf"  leaf/.style={{draw, align=center, inner sep={sep}, text width={leaf_width}cm}},",
           rf"  defer/.style={{draw, dashed, fill=white, align=center, inner sep={sep}, text width={leaf_width}cm}},",
           rf"  edge/.style={{draw, line width=0.4pt}}, lab/.style={{font={lab_font}, fill=white, inner sep=0.6pt}}]"]
    ys = [p[1] for p in pos.values()]
    top, bot = Y(max(ys)) + 0.75, Y(min(ys)) - 0.5
    stages = sorted(start)
    for i, k in enumerate(stages):
        x0 = X(start[k]) - 0.5 * dx
        x1 = X(start[k] + dis[k]) + 0.5 * dx
        if i % 2 == 0:
            out.append(rf"\fill[tcdtBand] ({x0:.2f},{bot:.2f}) rectangle ({x1:.2f},{top + 0.5:.2f});")
        title = stage_titles[i] if stage_titles else rf"$t_{k}$"
        out.append(rf"\node[font={title_font}] at ({0.5 * (x0 + x1):.2f},{top + 0.22:.2f}) {{{title}}};")
    nodes, edges = [], []

    def emit(nd, parent=None, lab=None):
        c, y = pos[nd["id"]]
        name = f"n{nd['id']}"
        pct = f"{100 * nd['risk']:.0f}\\%" if nd["risk"] is not None else "--"
        if nd["kind"] == "split":
            txt = feature_label(nd["feature"]) + rf"\\\mbox{{$n={nd['n']}$}}"
            nodes.append(rf"\node[split] ({name}) at ({X(c):.2f},{Y(y):.2f}) {{{txt}}};")
            lft, rgt = branch_labels(nd["feature"], nd["threshold"])
            emit(nd["left"], name, lft)
            emit(nd["right"], name, rgt)
        else:
            k = nd["stage"]
            body = rf"\mbox{{$n={nd['n']}$, {pct}}}" if leaf_lines == 2 else rf"\mbox{{$n={nd['n']}$}}\\{pct}"
            if nd["action"] == "flag":
                fill = STAGE_FILL[min(k, 6) - 1]
                tc = "white" if k <= 2 else "black"
                nodes.append(rf"\node[leaf, fill={fill}, text={tc}] ({name}) at ({X(c):.2f},{Y(y):.2f}) {{\textbf{{flag}}\\{body}}};")
            elif nd["action"] == "clear":
                nodes.append(rf"\node[leaf, fill=white] ({name}) at ({X(c):.2f},{Y(y):.2f}) {{\textbf{{clear}}\\{body}}};")
            else:
                nodes.append(rf"\node[defer] ({name}) at ({X(c):.2f},{Y(y):.2f}) {{defer\\{body}}};")
                if nd.get("cont") is not None:
                    emit(nd["cont"], name, "")
        if parent is not None:
            pc, py = pos[int(parent[1:])]
            if abs(py - y) < 1e-9:
                edges.append(rf"\draw[edge, densely dashed, -{{Latex[length=1.6mm]}}] ({parent}.east) -- ({name}.west);")
            else:
                edges.append(rf"\draw[edge, -{{Latex[length=1.6mm]}}] ({parent}.east) -- ++(0.12,0) |- "
                             rf"node[lab, above=0.4pt, pos=0.72] {{{lab}}} ({name}.west);")

    emit(root)
    out += nodes + edges + [r"\end{tikzpicture}"]
    pic = "\n".join(out)
    if not standalone:
        return pic
    return ("\\documentclass[border=4pt]{standalone}\n\\usepackage{tikz}\n\\usetikzlibrary{arrows.meta,positioning,calc}\n"
            + PREAMBLE_COLORS + "\\begin{document}\n" + pic + "\n\\end{document}\n")
