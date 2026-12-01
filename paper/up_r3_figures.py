"""up_r3_figures.py -- figure of the capacity-matched comparison (University of Pannonia case, rolling training).
Reads results_r3/up_r3_capacity_metrics.csv and up_r3_pooled_metrics.csv; writes up_r3_fig_capacity.png/.pdf.
Usage:  python up_r3_figures.py"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
if "IPython" not in sys.modules:
    matplotlib.use("Agg")          # keep the inline backend inside a notebook
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = os.environ.get("UP_OUT", os.path.join("results_r3", "up"))
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
STY = {"tcdt": ("#0072B2", "o", "TCDT"), "landmark": ("#56B4E9", "s", "Landmark cascade"),
       "filtered": ("#1b7837", "^", "Filtered cascade"), "survtree": ("#CC79A7", "D", "Landmark survival trees"),
       "logit": ("#009E73", "v", "Logistic cascade"), "forest": ("#7A5195", "P", "Forest cascade")}

def main():
    cm = pd.read_csv(f"{OUT}/up_r3_capacity_metrics.csv"); pm = pd.read_csv(f"{OUT}/up_r3_pooled_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(4.76, 3.05), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, pool, title in zip(axes, ["2017-2018", "2019"], ["Cohorts 2017–2018 (primary)", "Cohort 2019 (sensitivity)"]):
        d = cm[cm.pool == pool]; n = int(d.n.iloc[0]); ev = int(d.events.iloc[0])
        xs = np.linspace(0, 0.75, 50)
        ax.plot(xs, np.minimum(1, xs * n / ev), ls=":", color="#8c8c8c", lw=0.8, zorder=0)   # every alarm a true event
        for m, (c, mk, lab) in STY.items():
            g = d[d.model == m].sort_values(["alarm_rate", "timely_sensitivity"])
            ax.plot(g.alarm_rate, g.timely_sensitivity, color=c, marker=mk, ms=3.6 if m == "tcdt" else 3,
                    lw=1.4 if m == "tcdt" else 0.8, label=lab, zorder=3 if m == "tcdt" else 2)
            q = pm[(pm.design == "rolling") & (pm.pool == pool) & (pm.model == m)]
            ax.plot(q.alarm_rate, q.timely_sensitivity, marker=mk, mfc="white", mec=c, ms=3.6, ls="none", zorder=4)
        ax.set_title(title, loc="left"); ax.set_xlabel("Share of students flagged")
        ax.set_xlim(0, 0.75); ax.set_ylim(0, 1.0); ax.margins(0.04)
        ax.text(0.02, 0.97, f"n = {n}, {ev} events", transform=ax.transAxes, va="top", fontsize=7)
        ax.text(0.015, 0.47 if pool == "2017-2018" else 0.62, "every alarm\na true event", fontsize=7, color="#6f6f6f")
    axes[0].set_ylabel("Timely sensitivity")
    h, l = axes[0].get_legend_handles_labels()
    h += [Line2D([], [], marker="o", mfc="white", mec="#555555", ls="none", ms=3.6)]; l += ["Threshold 0.5 (open marker)"]
    fig.subplots_adjust(left=0.1, right=0.98, top=0.92, bottom=0.33)
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, handlelength=1.6, bbox_to_anchor=(0.5, 0.0), columnspacing=1.0)
    fig.savefig(f"{OUT}/up_r3_fig_capacity.png", dpi=300); fig.savefig(f"{OUT}/up_r3_fig_capacity.pdf")

if __name__ == "__main__":
    main()
