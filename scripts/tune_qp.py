"""Grid search over the two QP settings that matter most, on seeds that are not used for reporting.

results/tune_qp_coarse.csv: the default grid. results/tune_qp.csv: the refinement around the best point,
python scripts/tune_qp.py --alphas 0 0.25 --margins 1.25 1.5 1.75 2 --out tune_qp.csv
"""
import argparse
from dataclasses import replace

import numpy as np

from evaluate import DEV_CELLS, ROOT, run_jobs, save_csv
from qp_grip import QPParams

ALPHAS = [0, .5, 1, 1.5, 2]
MARGINS = [.5, 1, 1.5, 2.5]
SEEDS = range(101, 121)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", type=float, nargs="+", default=ALPHAS)
    ap.add_argument("--margins", type=float, nargs="+", default=MARGINS)
    ap.add_argument("--out", default="tune_qp_coarse.csv")
    args = ap.parse_args()
    grid = [(a, m) for a in args.alphas for m in args.margins]
    jobs = [("C", mass, mu, s, replace(QPParams(), alpha=a, margin=m))
            for a, m in grid for mass, mu in DEV_CELLS for s in SEEDS]
    rows = run_jobs(jobs)
    n = len(DEV_CELLS) * len(SEEDS)
    for i, r in enumerate(rows):
        r["alpha"], r["margin"] = grid[i // n]
    save_csv(ROOT / "results" / args.out, rows)
    print("cells:", DEV_CELLS)
    for i, (a, m) in enumerate(grid):
        block = rows[i * n:(i + 1) * n]
        per_cell = [sum(r["success"] for r in block[j:j + len(SEEDS)]) for j in range(0, n, len(SEEDS))]
        print(f"alpha {a:<4} margin {m:<4} success {np.mean([r['success'] for r in block]):.3f} "
              f"squeeze {np.mean([r['squeeze_n'] for r in block]):5.1f}  {per_cell}")
