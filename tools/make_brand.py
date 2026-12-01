"""Banner, logo and favicon of the documentation (docs/_static), drawn with matplotlib.

The motif is a staged tree: one shaded band per decision time, a split that asks a
question known at that time, an alarm cell (darker = earlier) and a dashed deferral
that hands the undecided objects to the next decision time."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "_static")
BLUES = ["#08306B", "#2171B5", "#6BAED6"]
BRAND, NAVY, VERM, BAND = "#285780", "#14304a", "#D55E00", "#EEF2F6"


def motif(ax, x0=0.0, w=3.0, h=1.6, lw=2.2):
    bw = w / 3
    for k in range(3):
        if k % 2 == 0:
            ax.add_patch(Rectangle((x0 + k * bw, 0), bw, h, color=BAND, lw=0, zorder=0))
    for k in range(3):
        cx = x0 + k * bw + 0.30 * bw
        cy = h * (0.68 - 0.12 * k)
        ax.add_patch(FancyBboxPatch((cx - 0.13 * bw, cy - 0.09 * h), 0.26 * bw, 0.18 * h,
                                    boxstyle="round,pad=0.01,rounding_size=0.04", fc="white", ec=NAVY, lw=lw, zorder=3))
        fx, fy = x0 + k * bw + 0.72 * bw, cy - 0.30 * h
        ax.add_patch(Rectangle((fx - 0.12 * bw, fy - 0.08 * h), 0.24 * bw, 0.16 * h, fc=BLUES[k], ec=NAVY, lw=lw, zorder=3))
        ax.plot([cx + 0.13 * bw, cx + 0.2 * bw, cx + 0.2 * bw, fx - 0.12 * bw], [cy, cy, fy, fy], color=NAVY, lw=lw, zorder=2)
        if k < 2:
            dx, dy = x0 + k * bw + 0.72 * bw, cy
            ax.add_patch(Rectangle((dx - 0.12 * bw, dy - 0.08 * h), 0.24 * bw, 0.16 * h, fc="white", ec=NAVY, lw=lw,
                                   ls=(0, (2.2, 1.6)), zorder=3))
            ax.plot([cx + 0.13 * bw, dx - 0.12 * bw], [cy, dy], color=NAVY, lw=lw, zorder=2)
            nx = x0 + (k + 1) * bw + 0.30 * bw - 0.13 * bw
            ny = h * (0.68 - 0.12 * (k + 1))
            ax.annotate("", (nx, ny), (dx + 0.12 * bw, dy), zorder=2,
                        arrowprops=dict(arrowstyle="-|>", lw=lw, ls=(0, (2.2, 1.6)), color=NAVY, shrinkA=0, shrinkB=0,
                                        mutation_scale=12))
        else:
            ax.add_patch(Rectangle((fx - 0.12 * bw, cy - 0.08 * h), 0.24 * bw, 0.16 * h, fc="white", ec=NAVY, lw=lw, zorder=3))
            ax.plot([cx + 0.13 * bw, fx - 0.12 * bw], [cy, cy], color=NAVY, lw=lw, zorder=2)


def banner():
    fig = plt.figure(figsize=(16, 4), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 8); ax.set_ylim(0, 2); ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 8, 2, color="white", zorder=-1))
    motif(ax, x0=0.25, w=3.1, h=2.0)
    ax.text(3.75, 1.18, "tcdtree", fontsize=64, fontweight="bold", color=NAVY, va="center")
    ax.text(3.78, 0.62, "temporally consistent decision trees\nfor early warning on shrinking risk sets",
            fontsize=21, color=BRAND, va="center", linespacing=1.3)
    ax.add_patch(Rectangle((3.78, 0.22), 0.7, 0.04, color=VERM))
    fig.savefig(os.path.join(OUT, "banner.png"), dpi=100)
    plt.close(fig)


def logo():
    fig = plt.figure(figsize=(4, 4), dpi=128)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 3); ax.set_ylim(-0.7, 2.3); ax.axis("off")
    motif(ax, x0=0.0, w=3.0, h=1.6, lw=3.0)
    ax.text(1.5, -0.35, "tcdtree", fontsize=40, fontweight="bold", color=NAVY, ha="center", va="center")
    fig.savefig(os.path.join(OUT, "logo.png"), dpi=128, transparent=True)
    plt.close(fig)
    fig = plt.figure(figsize=(1, 1), dpi=64)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.06, 0.06), 0.88, 0.88, boxstyle="round,pad=0,rounding_size=0.18", fc=BRAND, lw=0))
    ax.add_patch(Rectangle((0.2, 0.52), 0.26, 0.2, fc="white", lw=0))
    ax.add_patch(Rectangle((0.56, 0.52), 0.24, 0.2, fc=BLUES[2], lw=0))
    ax.add_patch(Rectangle((0.56, 0.24), 0.24, 0.2, fc="white", lw=0))
    fig.savefig(os.path.join(OUT, "favicon.png"), dpi=64, transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    banner(); logo()
    print("written to", os.path.abspath(OUT))
