"""Summary tables, paired tests and figures from the test files written by final_eval.py."""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paired import compare  # noqa: E402

E_SEEDS = ["E-s1", "E-s2", "E-s3"]
# (name, legend label, colour, marker)
LINES = [("A", "A: frozen policy", "#257de0", "o"), ("B-tuned", "B: tuned constant squeeze, 40 N", "#f47230", "s"),
         ("S-est", "S-est: D without the QP", "#7a7a7a", "P"), ("D", "D: QP + estimator", "#f2a600", "D"),
         ("E", "E: residual RL (3 seeds)", "#ee7fac", "v")]
# (first, second, question). Only the first one was planned as the main test.
PAIRS = {"box": [("D", "B-tuned", "MAIN: D against the tuned constant squeeze"), ("S-est", "B-tuned", "does knowing the load help?"),
                 ("D", "S-est", "does the QP help?"), ("D", "D-noslip", "does the slip signal help?"),
                 ("D", "C", "estimated against true load"), ("D-total", "D", "counting the policy's own squeeze"),
                 ("D", "B30", "against the untuned 30 N"), ("D", "A", "against the frozen policy"),
                 *[(e, "D", "residual RL against D") for e in E_SEEDS]],
         "cart": [("B-tuned", "A", ""), ("C", "A", ""), ("D", "A", ""), ("D-total", "A", ""), ("D", "B-tuned", "")]}


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes in n trials."""
    p, d = k / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0., mid - half), min(1., mid + half)


def summary(rows):
    n = len(rows)
    k = sum(r["success"] == "True" for r in rows)
    lo, hi = wilson(k, n)
    mean = lambda key: round(float(np.mean([float(r[key]) for r in rows])), 3)
    return dict(n=n, success=k, rate=round(k / n, 4), ci_low=round(float(lo), 4), ci_high=round(float(hi), 4),
                falls=sum(r["fell"] == "True" for r in rows), drops=sum(r["dropped"] == "True" for r in rows),
                squeeze_n=mean("squeeze_n"), saturated=mean("saturated"), qp_fallback_steps=mean("infeasible"))


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def tables(task, rows, folder):
    """Write test_<task>_summary.csv and return its rows, and the paired tests."""
    groups = {}
    for r in rows:
        for cell in [("all", "all"), (r["mass"], r["mu"])]:
            groups.setdefault((r["method"], *cell), []).append(r)
    table = []
    for (m, mass, mu), g in groups.items():
        table.append(dict(method=m, mass=mass, mu=mu, **summary(g)))
        if task == "cart":  # the two halves of success on the cart task
            table[-1].update(placed=sum(r["placed"] == "True" for r in g), finished=sum(r["fell"] == "False" for r in g))
    # E as one method: the mean of the three seeds. No pooled interval, as the seeds share the test episodes.
    for cell in sorted({(t["mass"], t["mu"]) for t in table}) if task == "box" else []:
        runs = [t for t in table if t["method"] in E_SEEDS and (t["mass"], t["mu"]) == cell]
        keys = ["n", "success", "rate", "falls", "drops", "squeeze_n", "saturated", "qp_fallback_steps"]
        table.append(dict(method="E", mass=cell[0], mu=cell[1], ci_low="", ci_high="",
                          **{k: round(float(np.mean([t[k] for t in runs])), 4) for k in keys}))
    write(folder / f"test_{task}_summary.csv", table)
    print(f"\n{task} task")
    for t in table:
        if t["mass"] == "all":
            print(f"{t['method']:8} {100 * t['rate']:5.1f}%  [{t['ci_low']}, {t['ci_high']}]  falls {t['falls']}  drops {t['drops']}  "
                  f"squeeze {t['squeeze_n']}  saturated {t['saturated']}" + (f"  placed {t['placed']}  finished {t['finished']}" if task == "cart" else ""))
    success = {}
    for r in rows:
        success.setdefault(r["method"], {})[r["mass"], r["mu"], r["seed"]] = r["success"] == "True"
    pairs = [dict(task=task, first=a, second=b, question=why, **compare(success[a], success[b])) for a, b, why in PAIRS[task]]
    for t in pairs:
        print(f"{t['first']} - {t['second']}: {100 * t['difference']:+.1f} points [{100 * t['low']:+.1f}, {100 * t['high']:+.1f}], "
              f"{t['wins']} wins {t['losses']} losses, p = {t['p']:.2g}  {t['question']}")
    return table, pairs


def plot(table, frictions, lines, title, path):
    find = {(t["method"], float(t["mass"]), float(t["mu"])): t for t in table if t["mass"] != "all"}
    masses = sorted({k[1] for k in find})
    rows = len(frictions) // 2 if len(frictions) > 3 else 1
    fig, axes = plt.subplots(rows, len(frictions) // rows, figsize=(9, 4 * rows), sharex=True, sharey=True)
    for ax, mu in zip(axes.flat, frictions):
        for name, label, colour, marker in lines:
            y = [100 * find[name, m, mu]["rate"] for m in masses]
            ax.plot(masses, y, color=colour, marker=marker, lw=2, ms=6, label=label)
            if name == "E":  # band: lowest to highest seed
                seeds = np.array([[100 * find[s, m, mu]["rate"] for m in masses] for s in E_SEEDS])
                ax.fill_between(masses, seeds.min(0), seeds.max(0), color=colour, alpha=.18, lw=0)
            else:  # bars: 95% Wilson interval
                lo = [y[i] - 100 * find[name, m, mu]["ci_low"] for i, m in enumerate(masses)]
                hi = [100 * find[name, m, mu]["ci_high"] - y[i] for i, m in enumerate(masses)]
                ax.errorbar(masses, y, yerr=np.clip([lo, hi], 0, None), color=colour, fmt="none", lw=1, capsize=2)
        ax.set_title(f"hand friction {mu}")
        ax.grid(alpha=.25)
        ax.set_ylim(-4, 104)
    for ax in np.atleast_2d(axes)[-1]:
        ax.set_xlabel("box mass [kg]")
    for ax in np.atleast_2d(axes)[:, 0]:
        ax.set_ylabel("success [%]")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, .07 if rows > 1 else .13, 1, 1))
    fig.savefig(path, dpi=140)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "results", help="folder with test_box.csv and test_cart.csv")
    ap.add_argument("--media", type=Path, default=ROOT / "media")
    args = ap.parse_args()
    pairs = []
    for task in ("box", "cart"):
        rows = list(csv.DictReader(open(args.results / f"test_{task}.csv")))
        table, tests = tables(task, rows, args.results)
        pairs += tests
        frictions = sorted({float(r["mu"]) for r in rows})
        if task == "box":
            plot(table, frictions, LINES, "Box carry on test seeds (bars: 95% interval; band: range of E's seeds)", args.media / "results.png")
        else:
            lines = [line for line in LINES if line[0] in ("A", "B-tuned", "D")]
            plot(table, frictions, lines, "Second base policy: box onto a cart (bars: 95% interval)", args.media / "cart.png")
    write(args.results / "test_pairs.csv", pairs)
