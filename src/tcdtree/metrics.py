"""Timing-aware evaluation measures for early-warning policies and hazard models.

Accuracy computed at the end of the observation window rewards an alarm
irrespective of whether the object was still present when the alarm could have
been raised.  The measures below therefore separate *timely* alarms (raised no
later than the last decision time at which the object was still at risk) from
late ones, measure the calendar *lead* of alarms and the *workload* (share of
objects flagged), and score hazard predictions by an interval Brier score with
inverse probability of censoring weights and a concordance index.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

__all__ = [
    "classification_metrics", "timeliness_metrics", "lead_time_metrics", "alarm_rate", "event_fate",
    "interval_brier", "concordance_index", "kaplan_meier",
]


def classification_metrics(y, pred) -> Dict[str, float]:
    """Accuracy, sensitivity, specificity, precision, F1, balanced accuracy, MCC and the confusion counts."""
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())

    def div(a, b):
        return a / b if b else float("nan")

    sens, spec, prec = div(tp, tp + fn), div(tn, tn + fp), div(tp, tp + fp)
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return {"accuracy": div(tp + tn, len(y)), "sensitivity": sens, "specificity": spec,
            "precision": prec, "f1": div(2 * tp, 2 * tp + fp + fn),
            "balanced_accuracy": (sens + spec) / 2, "mcc": div(tp * tn - fp * fn, den),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def timeliness_metrics(y, pred, flag_stage, last_stage) -> Dict[str, float]:
    """Timing of the alarms among the true events.

    ``last_stage[i]`` is the last decision time at which object ``i`` was at
    risk.  An alarm is *timely* when it is raised no later than that time
    (``lead = last_stage - flag_stage >= 0``) and *ahead* when ``lead >= 1``.
    Timely and ahead sensitivity are the shares of all events that receive such
    alarms.
    """
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    lead = np.asarray(last_stage) - np.asarray(flag_stage)
    ev, hit = y == 1, (y == 1) & (pred == 1)

    def div(a, b):
        return a / b if b else float("nan")

    return {"timely_sensitivity": div(int((hit & (lead >= 0)).sum()), int(ev.sum())),
            "ahead_sensitivity": div(int((hit & (lead >= 1)).sum()), int(ev.sum())),
            "mean_flag_stage": float(np.asarray(flag_stage)[hit].mean()) if hit.any() else float("nan"),
            "mean_lead": float(lead[hit].mean()) if hit.any() else float("nan")}


def lead_time_metrics(y, pred, flag_stage, event_time, t_grid, deltas=(0.0,)) -> Dict[str, float]:
    """Calendar lead of the alarms among the true events.

    The alarm time is ``t_grid`` at the flagging decision time and the lead is
    the event time minus the alarm time.  ``actionable_d`` is the share of all
    events flagged at least ``d`` time units before the event (``d = 0``:
    strictly before).
    """
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    st = np.asarray(flag_stage).astype(int)
    ev = y == 1
    at = np.asarray(t_grid, float)[np.clip(st, 1, len(t_grid)) - 1]
    lead = np.asarray(event_time, float) - at
    hit = ev & (pred == 1)
    out = {}
    for d in deltas:
        ok = hit & ((lead > 0) if d == 0 else (lead >= d))
        out[f"actionable_{d:g}"] = float(ok.sum() / ev.sum()) if ev.any() else float("nan")
    good = hit & (lead > 0)
    out["median_lead"] = float(np.median(lead[good])) if good.any() else float("nan")
    out["mean_lead_time"] = float(np.mean(lead[good])) if good.any() else float("nan")
    return out


def alarm_rate(pred) -> float:
    """Alarm workload: the share of objects flagged."""
    return float(np.asarray(pred).mean())


def event_fate(y, pred, stage, last) -> Dict[str, int]:
    """Fate of the true events: flagged while at risk, flagged only after leaving, or never flagged."""
    y, pred, lead = np.asarray(y), np.asarray(pred), np.asarray(last) - np.asarray(stage)
    hit = (y == 1) & (pred == 1)
    return {"events": int((y == 1).sum()), "events_flagged_while_at_risk": int((hit & (lead >= 0)).sum()),
            "events_flagged_after_leaving": int((hit & (lead < 0)).sum()),
            "events_not_flagged": int(((y == 1) & (pred == 0)).sum())}


def interval_brier(p_surv, event, time, delta: float) -> float:
    """Brier score of predicted probabilities of surviving one period.

    For the objects at risk at the start of the period, with inverse probability
    of censoring weights (Graf et al. 1999) for censoring inside it.  ``time`` is
    the time from the start of the period to the event or censoring, or
    ``delta`` (the period length) if the object is still present at its end.
    """
    p = np.asarray(p_surv, float)
    e = np.asarray(event, bool)
    t = np.asarray(time, float)
    cens = (~e) & (t < delta)
    u = np.unique(t[cens])                       # Kaplan-Meier of the censoring times
    G_at = []
    g = 1.0
    for v in u:
        g *= 1.0 - ((t == v) & cens).sum() / (t >= v).sum()
        G_at.append(g)
    G_at = np.asarray(G_at)

    def G_before(x):                             # G(x-)
        j = np.searchsorted(u, x, side="left") - 1
        return np.where(j >= 0, G_at[np.clip(j, 0, None)] if len(u) else 1.0, 1.0)

    def G_upto(x):                               # G(x)
        j = np.searchsorted(u, x, side="right") - 1
        return np.where(j >= 0, G_at[np.clip(j, 0, None)] if len(u) else 1.0, 1.0)

    survived = (~e) & (t >= delta)
    w = np.zeros(len(p))
    w[e] = 1.0 / G_before(t[e])
    w[survived] = 1.0 / G_upto(np.full(survived.sum(), delta))
    Y = survived.astype(float)
    return float(np.sum(w * (Y - p) ** 2) / len(p))


def concordance_index(h, event, time, group=None) -> float:
    """Harrell-type concordance of predicted hazards among the objects at risk in one period.

    A pair ``(i, j)`` is comparable if ``i`` has the event at ``t_i`` and ``j`` is
    still under observation after ``t_i`` (``t_j > t_i``, or ``t_j = t_i``
    without event); it is concordant if ``h_i > h_j``; ties in ``h`` count 1/2.
    With ``group`` only pairs inside the same group (for example the same test
    fold) are compared.
    """
    h, e, t = np.asarray(h, float), np.asarray(event, bool), np.asarray(time, float)
    g = np.zeros(len(h)) if group is None else np.asarray(group)
    num = den = 0.0
    for i in np.flatnonzero(e):
        comp = ((t > t[i]) | ((t == t[i]) & ~e)) & (g == g[i])
        comp[i] = False
        hj = h[comp]
        den += comp.sum()
        num += (h[i] > hj).sum() + 0.5 * (h[i] == hj).sum()
    return num / den if den else float("nan")


def kaplan_meier(time, event, at):
    """Kaplan-Meier survival probabilities at the times ``at``."""
    time, event = np.asarray(time, float), np.asarray(event, bool)
    s, res, grid = 1.0, [], np.unique(time[event])
    surv = []
    for u in grid:
        n = (time >= u).sum()
        d = ((time == u) & event).sum()
        s *= 1.0 - d / n
        surv.append(s)
    surv = np.asarray(surv)
    for a in np.atleast_1d(at):
        j = np.searchsorted(grid, a, side="right") - 1
        res.append(1.0 if j < 0 else surv[j])
    return np.asarray(res)
