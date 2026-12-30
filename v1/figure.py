"""Main figure: what a carry depends on, and how the decision rules compare.  python v1/figure.py data/v1/test.jsonl media/v1_results.png"""
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiment import RECORDS, table  # noqa: E402
from planner import load_records  # noqa: E402

INK, GREY, BLUE, ORANGE = "#222222", "#6B6B6B", "#1F5FA8", "#C4570C"
NAMES = {"ignore load": "Ignore the load", "weight limits": "Best weight limits", "success limit": "Best success limit",
         "planner, weight only": "Planner, weight only", "planner": "Planner", "true values, weight only": "True weight only",
         "true values": "True weight and friction"}


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, min(c - h, p), max(c + h, p)


def carries(ax, records):
    edges = np.arange(1.5, 4.6, .5)
    for (lo, hi), colour, marker, dash, label, dx in (((.45, .7), ORANGE, "s", "--", "Slippery (friction 0.45 to 0.70)", -.03),
                                                      ((.7, 1.1), BLUE, "o", "-", "Grippy (0.70 to 1.10)", .03)):
        x, y = [], []
        for a in edges[:-1]:
            v = [r["outcome"] == "delivered" for r in records if r["action"] == "carry" and a <= r["mass"] < a + .5 and lo <= r["mu"] < hi]
            if len(v) >= 5:
                x.append(a + .25 + dx)
                y.append(wilson(sum(v), len(v)))
        y = 100 * np.array(y)
        ax.errorbar(x, y[:, 0], [y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], color=colour, marker=marker, ls=dash, ms=5, lw=1.4, elinewidth=1, label=label)
    ax.set(xlabel="Box weight (kg)", ylabel="Lifted boxes delivered (%)", ylim=(-4, 104), xticks=edges)
    ax.set_title("a  Friction changes which boxes arrive", loc="left")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.2))


def methods(ax, results):
    data = table(results)
    rng = np.random.default_rng(0)
    order = [m for m in NAMES if m in data]
    for y, m in enumerate(order[::-1]):
        s = np.array([r["score"] for r in data[m]])
        lo, hi = np.percentile(s[rng.integers(len(s), size=(10_000, len(s)))].mean(1), [2.5, 97.5])
        true = m.startswith("true")
        colour = BLUE if m == "planner" else GREY
        ax.plot([lo, hi], [y, y], color=colour, lw=2.2 if m == "planner" else 1.4)
        ax.plot(s.mean(), y, "o", ms=7, color=colour, mfc="white" if true else colour, mew=1.4)
        ax.text(hi, y + .16, f" {s.mean():.2f}", color=colour, va="bottom", ha="right", fontsize=9)
    ax.set(yticks=range(len(order)), yticklabels=[NAMES[m] for m in order[::-1]], ylim=(-.6, len(order) - .3),
           xlabel=f"Score per layout (mean, 95% interval, {len(s)} layouts)")
    ax.margins(x=.08)
    ax.grid(axis="x", color="#E4E4E4", lw=.7)
    ax.set_axisbelow(True)
    ax.set_title("b  Score: delivered minus failed carries", loc="left")
    ax.text(0, -.31, "Open circles: planner fed with the simulator's true values", transform=ax.transAxes, color=GREY, fontsize=9)


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 10,
                         "legend.fontsize": 9, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK})
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw=dict(width_ratios=(1, 1.15), wspace=.62))
    carries(a, load_records(RECORDS))
    methods(b, load_records(sys.argv[1]))
    fig.savefig(sys.argv[2], dpi=200, bbox_inches="tight", facecolor="white")
