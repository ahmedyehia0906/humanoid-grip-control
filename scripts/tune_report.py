"""Pick the best setting of every method from the tuning files, compare them pair by pair and plot the tuning curves.

The winners are scored on the seeds that chose them, so these numbers are a little optimistic.
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from make_results import summary  # noqa: E402
from paired import compare  # noqa: E402

# The -total methods needed larger margins, so they were tried at more settings than the others.
FILES = ["tune.csv", "tune_total.csv", "tune_total_wide.csv"]
# (first, second, what the pair isolates)
PAIRS = [("D", "B", "main comparison"), ("S-est", "B", "knowing the load"), ("D", "S-est", "the QP, estimated load"),
         ("D", "D-noslip", "the slip signal"), ("C", "S", "the QP, true load"), ("D", "C", "estimated against true load"),
         ("D-total", "D", "counting the policy's own squeeze"), ("C-total", "C", "the same, true values")]


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    groups = {}
    for name in FILES:
        for r in csv.DictReader(open(ROOT / "results" / name)):
            groups.setdefault((r["method"], r["setting"]), []).append(r)
    table = [dict(method=m, setting=s, best=False, **summary(g)) for (m, s), g in groups.items()]
    best = {}
    for t in table:
        if t["method"] not in best or t["success"] > best[t["method"]]["success"]:  # ties: the smaller setting
            best[t["method"]] = t
    for t in best.values():
        t["best"] = True
    for t in table:
        print(f"{t['method']:9} {t['setting']:5} {100 * t['rate']:5.1f}%  [{100 * t['ci_low']:.1f}, {100 * t['ci_high']:.1f}]  "
              f"falls {t['falls']:3}  drops {t['drops']:3}  squeeze {t['squeeze_n']:5.1f}  saturated {t['saturated']:.2f}{'  <- best' if t['best'] else ''}")
    write(ROOT / "results" / "tune_summary.csv", table)

    success = lambda m, s: {(r["mass"], r["mu"], r["seed"]): r["success"] == "True" for r in groups[m, s]}
    pairs = [(a, best[a]["setting"], b, best[b]["setting"], why) for a, b, why in PAIRS]
    pairs.append(("D", best["D"]["setting"], "B", "30", "against the old baseline"))
    tests = [dict(first=a, first_setting=sa, second=b, second_setting=sb, question=why, **compare(success(a, sa), success(b, sb)))
             for a, sa, b, sb, why in pairs]
    write(ROOT / "results" / "tune_pairs.csv", tests)
    print()
    for t in tests:
        print(f"{t['first']} {t['first_setting']} - {t['second']} {t['second_setting']}: {100 * t['difference']:+.1f} points "
              f"[{100 * t['low']:+.1f}, {100 * t['high']:+.1f}], {t['wins']} wins {t['losses']} losses, p = {t['p']:.4f}  ({t['question']})")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    lines = [("B", "B: constant squeeze", "#f47230", "s"), ("S", "S: schedule, true values", "#7a7a7a", "o"),
             ("S-est", "S-est: schedule, estimator", "#257de0", "v"), ("C", "C: QP, true values", "#00b894", "^"),
             ("D", "D: QP, estimator", "#f2a600", "D")]
    for name, label, colour, marker in lines:
        points = [t for t in table if t["method"] == name]
        x, y = [float(t["setting"]) for t in points], [100 * t["rate"] for t in points]
        error = [[a - 100 * t["ci_low"] for a, t in zip(y, points)], [100 * t["ci_high"] - a for a, t in zip(y, points)]]
        axes[int(name != "B")].errorbar(x, y, yerr=error, color=colour, marker=marker, lw=2, elinewidth=1, capsize=2, label=label)
    axes[0].set_xlabel("constant squeeze per hand [N]")
    axes[1].set_xlabel("margin")
    axes[0].set_ylabel("success over all 28 cells [%]")
    for ax in axes:
        ax.axhline(100 * best["A"]["rate"], color="k", lw=1, ls=":", label="A: frozen policy")
        ax.grid(alpha=.25)
        ax.set_ylim(15, 62)
        ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    fig.suptitle("Tuning on development seeds 901-920 (bars: 95% interval)")
    fig.tight_layout()
    fig.savefig(ROOT / "media" / "tuning.png", dpi=140)
