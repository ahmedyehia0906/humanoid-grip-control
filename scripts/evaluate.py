"""Run methods over a grid of box masses and friction values and save one CSV row per episode."""
import argparse
import csv
import multiprocessing as mp
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime
import osqp
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from estimator import learned_values  # noqa: E402
from harness import ARMS, BoxCarry, constant_squeeze  # noqa: E402
from qp_grip import QPGrip, QPParams, scheduled_squeeze, true_values  # noqa: E402
from residual_env import ResidualGrip  # noqa: E402

# S and S-est are C and D without the QP: the same desired squeeze applied directly.
# C-total and D-total subtract the squeeze the policy already applies.
METHODS = ["A", "B", "S", "S-est", "C", "D", "C-total", "D-total", "E"]
MODEL = ROOT / "models" / "estimator.pt"
POLICY = ROOT / "models" / "residual_s1.pt"
# (mass [kg], friction) used during development
DEV_CELLS = [(1, 1.0), (3, 1.0), (3.5, 1.0), (4, 1.0), (4.5, 1.0), (5, 1.0),
             (3.5, .7), (2, .7), (3, .5), (2, .5), (2, .35)]
env = None
policy = POLICY


def init_worker(policy_path, task="box"):
    global env, policy
    policy = policy_path
    torch.set_num_threads(1)
    env = BoxCarry(task=task)


def episode(job):
    """job = (method, mass, mu, seed, setting). setting: newtons for B, QPParams for S, S-est, C and D, or None."""
    method, mass, mu, seed, setting = job
    grip = qp = None
    if method == "B":
        grip = constant_squeeze(setting or 30)
    elif method == "E":
        grip = ResidualGrip(policy, seed)
    elif method != "A":
        estimate = true_values(mass, mu) if method in ("S", "C", "C-total") else learned_values(MODEL, seed)
        if method.startswith(("C", "D")):
            setting = setting or QPParams()
            if method.endswith("-total"):
                setting = replace(setting, total=True, n_min=0)
            grip = qp = QPGrip(estimate, setting)
        else:
            grip = scheduled_squeeze(estimate, setting or QPParams())
    squeeze, saturated = [], []

    def wrapped(e, k, out):
        f = grip(e, k, out)
        squeeze.append(np.mean(f[:, 0]))
        return f

    def on_step(e, k):
        if e.grip_window[0] <= k <= e.grip_window[1]:
            saturated.append(np.any(np.abs(e.d.ctrl[ARMS]) >= .99 * e.policy.torque_limits[ARMS]))

    result = env.run(mass, mu, seed, grip=grip and wrapped, on_step=on_step)
    # dropped: the box left the floor by 10 cm but was not held above 0.35 m through the carry (steps 150-270)
    z = env.box_z
    # (on the cart task: it left the floor but was not placed on the cart)
    carried = result["placed"] if env.task == "cart" else len(z) > 270 and min(z[150:270]) > .35
    dropped = max(z[:270]) > z[0] + .1 and not carried
    return dict(method=method, mass=mass, mu=mu, floor_mu=round(env.floor_mu, 3), seed=seed, **result, dropped=bool(dropped),
                squeeze_n=round(float(np.mean(squeeze)), 2) if squeeze else 0.0,
                saturated=round(float(np.mean(saturated)), 3) if saturated else 0.0,
                infeasible=qp.infeasible if qp else 0,
                solve_ms=round(1e3 * float(np.median(qp.solve_times)), 3) if qp and qp.solve_times else 0.0)


def run_jobs(jobs, workers=6, policy_path=POLICY, task="box"):
    with mp.get_context("spawn").Pool(workers, initializer=init_worker, initargs=(policy_path, task)) as pool:
        return pool.map(episode, jobs, chunksize=1)


def save_csv(path, rows):
    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    meta = dict(commit=git.stdout.strip() if git.returncode == 0 else "uncommitted",
                numpy=np.__version__, torch=torch.__version__, mujoco=mujoco.__version__, onnxruntime=onnxruntime.__version__, osqp=osqp.__version__)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) + list(meta))
        w.writeheader()
        w.writerows({**r, **meta} for r in rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=METHODS[:-1], choices=METHODS)
    ap.add_argument("--seeds", type=int, nargs=2, default=[1, 20], help="first and last seed")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "results" / "dev.csv"))
    ap.add_argument("--policy", default=str(POLICY), help="residual policy used by method E")
    args = ap.parse_args()
    seeds = range(args.seeds[0], args.seeds[1] + 1)
    rows = run_jobs([(m, mass, mu, s, None) for m in args.methods for mass, mu in DEV_CELLS for s in seeds],
                    args.workers, args.policy)
    save_csv(args.out, rows)
    print("mass   mu  " + "  ".join(f"{m:>5}" for m in args.methods))
    for mass, mu in DEV_CELLS:
        n = [sum(r["success"] for r in rows if (r["method"], r["mass"], r["mu"]) == (m, mass, mu))
             for m in args.methods]
        print(f"{mass:<4} {mu:<5}" + "  ".join(f"{x:>2}/{len(seeds)}" for x in n))
