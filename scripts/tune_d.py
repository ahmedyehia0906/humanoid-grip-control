"""Choose how much method D raises the squeeze when the estimator expects slip, on development seeds."""
from dataclasses import replace

import numpy as np

from evaluate import DEV_CELLS, ROOT, run_jobs, save_csv
from qp_grip import QPParams

GAINS = [0, .25, .5, 1]
SEEDS = range(101, 121)

if __name__ == "__main__":
    jobs = [("D", mass, mu, s, replace(QPParams(), slip_gain=g)) for g in GAINS for mass, mu in DEV_CELLS for s in SEEDS]
    rows = run_jobs(jobs)
    n = len(DEV_CELLS) * len(SEEDS)
    for i, r in enumerate(rows):
        r["slip_gain"] = GAINS[i // n]
    save_csv(ROOT / "results" / "tune_d.csv", rows)
    for i, gain in enumerate(GAINS):
        block = rows[i * n:(i + 1) * n]
        per_cell = [sum(r["success"] for r in block[j:j + len(SEEDS)]) for j in range(0, n, len(SEEDS))]
        print(f"gain {gain:<5} success {np.mean([r['success'] for r in block]):.3f} "
              f"squeeze {np.mean([r['squeeze_n'] for r in block]):5.1f}  {per_cell}")
