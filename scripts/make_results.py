"""Summary table and main figure from results/test.csv (written by final_eval.py)."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
E_SEEDS = ["E-s1", "E-s2", "E-s3"]
# (name, legend label, colour, marker)
LINES = [("A", "A: frozen policy", "#257de0", "o"), ("B", "B: 30 N squeeze", "#f47230", "s"),
         ("C", "C: QP, true values", "#00b894", "^"), ("D", "D: QP + estimator", "#f2a600", "D"),
         ("E", "E: residual RL (3 seeds)", "#ee7fac", "v")]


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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "results" / "test.csv"))
    ap.add_argument("--table", default=str(ROOT / "results" / "test_summary.csv"))
    ap.add_argument("--figure", default=str(ROOT / "media" / "results.png"))
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.data)))
    groups = {}
    for r in rows:
        for cell in [("all", "all"), (r["mass"], r["mu"])]:
            groups.setdefault((r["method"], *cell), []).append(r)
    table = [dict(method=m, mass=mass, mu=mu, **summary(g)) for (m, mass, mu), g in groups.items()]
    # E as one method: the mean of the three seeds. No pooled interval, as the seeds share the test episodes.
    for cell in sorted({(t["mass"], t["mu"]) for t in table}):
        runs = [t for t in table if t["method"] in E_SEEDS and (t["mass"], t["mu"]) == cell]
        keys = ["n", "success", "rate", "falls", "drops", "squeeze_n", "saturated", "qp_fallback_steps"]
        table.append(dict(method="E", mass=cell[0], mu=cell[1], ci_low="", ci_high="",
                          **{k: round(float(np.mean([t[k] for t in runs])), 4) for k in keys}))
    with open(args.table, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    for t in table:
        if t["mass"] == "all":
            print(f"{t['method']:8} {100 * t['rate']:5.1f}%  [{t['ci_low']}, {t['ci_high']}]  falls {t['falls']}  "
                  f"drops {t['drops']}  squeeze {t['squeeze_n']}  saturated {t['saturated']}")

    find = {(t["method"], float(t["mass"]), float(t["mu"])): t for t in table if t["mass"] != "all"}
    masses = sorted({k[1] for k in find})
    frictions = sorted({k[2] for k in find})
    fig, axes = plt.subplots(2, 2, figsize=(9, 8), sharex=True, sharey=True)
    for ax, mu in zip(axes.flat, frictions):
        for name, label, colour, marker in LINES:
            y = [100 * find[name, m, mu]["rate"] for m in masses]
            ax.plot(masses, y, color=colour, marker=marker, lw=2, ms=6, label=label)
            if name == "E":  # band: lowest to highest seed
                seeds = np.array([[100 * find[s, m, mu]["rate"] for m in masses] for s in E_SEEDS])
                ax.fill_between(masses, seeds.min(0), seeds.max(0), color=colour, alpha=.18, lw=0)
            else:  # bars: 95% Wilson interval
                lo = [y[i] - 100 * find[name, m, mu]["ci_low"] for i, m in enumerate(masses)]
                hi = [100 * find[name, m, mu]["ci_high"] - y[i] for i, m in enumerate(masses)]
                ax.errorbar(masses, y, yerr=np.clip([lo, hi], 0, None), color=colour, fmt="none", lw=1, capsize=2)
        ax.set_title(f"friction {mu}")
        ax.grid(alpha=.25)
        ax.set_ylim(-4, 104)
    for ax in axes[1]:
        ax.set_xlabel("box mass [kg]")
    for ax in axes[:, 0]:
        ax.set_ylabel("success [%]")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Box carry success on test seeds (bars: 95% interval; band: range of E's seeds)")
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(args.figure, dpi=140)
