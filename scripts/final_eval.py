"""Final evaluation on test seeds with the frozen settings. Run once; make_results.py summarises the CSV."""
import argparse
import multiprocessing as mp
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import evaluate
from qp_grip import QPParams  # found because evaluate adds src/ to the path

ROOT = Path(__file__).resolve().parents[1]
MASSES = [1, 2, 3, 3.5, 4, 4.5, 5]
FRICTIONS = [.35, .5, .7, 1.0]
TEST_SEEDS = (10001, 10050)
# name -> (method in evaluate.py, controller settings, residual policy seed)
VARIANTS = {"A": ("A", None, None), "B": ("B", None, None), "C": ("C", None, None), "D": ("D", None, None),
            "D-noslip": ("D", replace(QPParams(), slip_gain=0.0), None),
            "E-s1": ("E", None, 1), "E-s2": ("E", None, 2), "E-s3": ("E", None, 3)}


def episode(job):
    name, mass, mu, seed = job
    method, params, policy_seed = VARIANTS[name]
    if policy_seed:
        evaluate.policy = ROOT / "models" / f"residual_s{policy_seed}.pt"
    row = evaluate.episode((method, mass, mu, seed, params))
    return {**row, "method": name}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs=2, default=TEST_SEEDS)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "results" / "test.csv"))
    args = ap.parse_args()
    if args.seeds[1] > 10000:  # guards for the test run
        if Path(args.out).exists():
            sys.exit(f"{args.out} already exists: the test seeds are run once")
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "src", "scripts", "models"],
                               capture_output=True, text=True, check=True).stdout
        if dirty:
            sys.exit("commit these before the test run:\n" + dirty)
    jobs = [(name, mass, mu, s) for name in VARIANTS for mass in MASSES for mu in FRICTIONS
            for s in range(args.seeds[0], args.seeds[1] + 1)]
    start, rows = time.time(), []
    with mp.get_context("spawn").Pool(args.workers, initializer=evaluate.init_worker,
                                      initargs=(evaluate.POLICY,)) as pool:
        for row in pool.imap(episode, jobs, chunksize=1):
            rows.append(row)
            if len(rows) % 500 == 0 or len(rows) == len(jobs):
                print(f"{len(rows)}/{len(jobs)} episodes, {time.time() - start:.0f} s", flush=True)
    evaluate.save_csv(args.out, rows)
