"""Two checks behind method D-total, on both tasks, with a constant added squeeze on development starts.

1. How good is the estimator, which was trained on the box task only?
2. Is the contact force the policy's own squeeze plus the added one? Compared with the same start without added force.
"""
import argparse
import multiprocessing as mp

import numpy as np

import evaluate
from estimator import OnlineEstimator
from evaluate import MODEL, ROOT, save_csv

CELLS = [(mass, mu) for mass in (1, 2, 3) for mu in (.7, 1.0)]
SEEDS, ADDED = range(901, 909), (0, 20, 40)


def init_worker(task):
    evaluate.init_worker(None, task)


def episode(job):
    """Per control step of the grip window: true squeeze, estimates, box height above its start."""
    mass, mu, seed, newtons = job
    env, online, rows = evaluate.env, OnlineEstimator(MODEL, seed), []

    def grip(e, k, out):
        m, f, _, n = online(e, k, out)
        rows.append([k, *e.squeeze(), m, f, *n, e.d.xpos[e.box][2]])
        return np.array([[newtons, 0, 0]] * 2, float)

    env.run(mass, mu, seed, grip=grip)
    return np.array(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    table = []
    for task in ("box", "cart"):
        jobs = [(mass, mu, s, n) for n in ADDED for mass, mu in CELLS for s in SEEDS]
        with mp.get_context("spawn").Pool(args.workers, initializer=init_worker, initargs=(task,)) as pool:
            runs = dict(zip(jobs, pool.map(episode, jobs)))
        held = {j: (r[:, 1:3] > 1).all(1) & (r[:, 7] > .4) for j, r in runs.items()}  # both hands hold the lifted box
        for n in ADDED:
            mine = [j for j in jobs if j[3] == n]
            x = np.concatenate([np.c_[r[h], np.full((h.sum(), 2), j[:2])] for j in mine for r, h in [(runs[j], held[j])]])
            gain = []  # true squeeze minus the squeeze of the frozen policy at the same step of the same start
            for j in mine:
                base = (*j[:3], 0)
                size = min(len(runs[j]), len(runs[base]))
                both = held[j][:size] & held[base][:size]
                gain.append((runs[j][:size, 1:3] - runs[base][:size, 1:3])[both])
            gain = np.concatenate(gain)
            table.append(dict(task=task, added=n, steps=len(x), true_squeeze=x[:, 1:3].mean(), estimated_squeeze=x[:, 5:7].mean(),
                              squeeze_abs_error=np.abs(x[:, 5:7] - x[:, 1:3]).mean(), mass_abs_error=np.abs(x[:, 3] - x[:, 8]).mean(),
                              mass_bias=(x[:, 3] - x[:, 8]).mean(), mu_abs_error=np.abs(x[:, 4] - x[:, 9]).mean(),
                              gain_steps=len(gain), squeeze_gained=gain.mean(), gain_abs_error=np.abs(gain - n).mean()))
            table[-1] = {k: round(float(v), 3) if isinstance(v, (float, np.floating)) else v for k, v in table[-1].items()}
            print(table[-1], flush=True)
    save_csv(ROOT / "results" / "check_transfer.csv", table)
