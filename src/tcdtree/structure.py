"""Structure of a fitted policy: temporal consistency, size and shape.

These are structural measures of how much a user has to read and ask; they
are not measures of usability.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from .ctree import CLEAR, DEFER, FLAG, Node

__all__ = [
    "tci", "decision_signature", "relevant_splits", "questions_to_leaf", "rule_paths",
    "structure_tcdt", "structure_cascade", "iter_splits",
]


def tci(root: Node, time_of) -> float:
    """Temporal consistency index of a tree.

    The share of split nodes whose variable is not observed earlier than that of
    the closest split above them; ``time_of(node)`` returns the decision time
    index of the variable of a split node.  The root split counts as consistent
    and a tree without splits has index one.  A temporally consistent decision
    tree has index one by construction; the index is descriptive only.
    """
    good = total = 0

    def rec(nd, t_parent):
        nonlocal good, total
        if nd is None:
            return
        if nd.kind == "split":
            t = time_of(nd)
            total += 1
            good += int(t_parent is None or t >= t_parent)
            rec(nd.left, t)
            rec(nd.right, t)
        else:
            rec(nd.cont, t_parent)

    rec(root, None)
    return good / total if total else 1.0


def decision_signature(node: Optional[Node], tau: float = 0.5):
    """Nested description of the decisions below a node.

    Two subtrees with the same signature lead to the same actions at the same
    decision times.
    """
    if node is None:
        return "none"
    if node.kind == "split":
        a, b = decision_signature(node.left, tau), decision_signature(node.right, tau)
        return a if a == b else (node.feature, node.threshold, a, b)
    action = node.action or (FLAG if node.risk >= tau else CLEAR)
    return (action, decision_signature(node.cont, tau)) if action == DEFER else action


def relevant_splits(node: Optional[Node], tau: float = 0.5) -> int:
    """Number of splits whose two branches differ in an action or in the later rule.

    The other splits only refine the risk estimate of a cell.
    """
    if node is None:
        return 0
    if node.kind == "split":
        differ = decision_signature(node.left, tau) != decision_signature(node.right, tau)
        return int(differ) + relevant_splits(node.left, tau) + relevant_splits(node.right, tau)
    return relevant_splits(node.cont, tau)


def questions_to_leaf(root: Node) -> Dict[int, int]:
    """Leaf id -> number of split tests from the root of the (staged) tree to the leaf."""
    out = {}

    def rec(nd, above):
        if nd.kind == "split":
            rec(nd.left, above + 1)
            rec(nd.right, above + 1)
        else:
            out[nd.id] = above
            if nd.cont is not None:
                rec(nd.cont, above)

    rec(root, 0)
    return out


def iter_splits(nd: Optional[Node]):
    """Split nodes of the within-stage part of a tree, depth first."""
    if nd is None or nd.kind != "split":
        return
    yield nd
    yield from iter_splits(nd.left)
    yield from iter_splits(nd.right)


def rule_paths(root: Node):
    """``(path length, variables)`` of every final cell of a staged tree."""
    out = []

    def rec(nd, depth, vars_):
        if nd.kind == "split":
            rec(nd.left, depth + 1, vars_ + [nd.feature])
            rec(nd.right, depth + 1, vars_ + [nd.feature])
        elif nd.cont is not None:
            rec(nd.cont, depth, vars_)
        else:
            out.append((depth, vars_))

    rec(root, 0, [])
    return out


def _summarise_paths(paths) -> Dict[str, float]:
    if not paths:
        return {"rules": 0, "max_path": 0, "mean_path": 0.0, "repeated_rules": 0}
    d = np.array([p[0] for p in paths], float)
    rep = sum(len(set(v)) < len(v) for _, v in paths)
    return {"rules": len(paths), "max_path": int(d.max()), "mean_path": float(d.mean()), "repeated_rules": int(rep)}


def structure_tcdt(t) -> Dict[str, float]:
    """Size and shape of a fitted :class:`~tcdtree.TCDT`.

    Rules (final cells), longest and mean rule length, rules that test a variable
    twice, number of splits, and defer cells without a subtree (whose objects
    are cleared without a later test).
    """
    out = _summarise_paths(rule_paths(t.root))
    nd = t.nodes()
    out["expanded_splits"] = sum(n.kind == "split" for n in nd)
    out["open_defer_cells"] = sum(n.kind == "leaf" and n.action == DEFER and n.cont is None for n in nd)
    return out


def structure_cascade(roots: Sequence[Node], tau: float, cap: int = 200000) -> Dict[str, float]:
    """Size and shape of the single tree obtained by expanding a cascade.

    The tree of the next decision time is copied below every cell that does not
    raise an alarm; the expanded tree makes the same decisions as the cascade.
    """
    K = len(roots)

    def lv_info(root):
        res = []

        def rec(nd, depth, vars_):
            if nd.kind == "split":
                rec(nd.left, depth + 1, vars_ + [nd.feature])
                rec(nd.right, depth + 1, vars_ + [nd.feature])
            else:
                res.append((depth, vars_, nd.risk >= tau))

        rec(root, 0, [])
        return res

    info = [lv_info(r) for r in roots]
    splits = [len(i) - 1 for i in info]                 # binary tree: splits = leaves - 1
    S = [0] * (K + 1)
    R = [0] * (K + 1)
    for k in range(K - 1, -1, -1):
        nonflag = sum(1 for d, v, f in info[k] if not f)
        flag = len(info[k]) - nonflag
        if k == K - 1:
            S[k], R[k] = splits[k], len(info[k])
        else:
            S[k] = splits[k] + nonflag * S[k + 1]
            R[k] = flag + nonflag * R[k + 1]
    paths = []

    def enum(k, depth, vars_):
        if len(paths) > cap:
            return
        for d, v, f in info[k]:
            if f or k == K - 1:
                paths.append((depth + d, vars_ + v))
            else:
                enum(k + 1, depth + d, vars_ + v)

    enum(0, 0, [])
    out = _summarise_paths(paths) if len(paths) <= cap else {"rules": R[0], "max_path": float("nan"),
                                                             "mean_path": float("nan"), "repeated_rules": float("nan")}
    out["rules"] = R[0]
    out["expanded_splits"] = S[0]
    out["open_defer_cells"] = 0
    return out
