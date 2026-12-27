"""Method E was trained with one friction for hands and floor. Does it lose success when the two differ?

Same development starts twice: floor friction equal to hand friction (as in training), and drawn separately.
"""
import argparse
import multiprocessing as mp
from functools import partial

import evaluate
from evaluate import ROOT, save_csv
from final_eval import FRICTIONS, MASSES
from harness import BoxCarry
from paired import compare
from tune import SEEDS


def episode(job):
    policy_seed, shared, mass, mu, seed = job
    evaluate.policy = ROOT / "models" / f"residual_s{policy_seed}.pt"
    evaluate.env.run = partial(BoxCarry.run, evaluate.env, floor_mu=mu if shared else None)
    row = evaluate.episode(("E", mass, mu, seed, None))
    return {**row, "method": f"E-s{policy_seed}", "shared_friction": shared}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    jobs = [(p, shared, mass, mu, s) for p in (1, 2, 3) for shared in (True, False)
            for mass in MASSES for mu in FRICTIONS for s in SEEDS]
    with mp.get_context("spawn").Pool(args.workers, initializer=evaluate.init_worker, initargs=(evaluate.POLICY,)) as pool:
        rows = pool.map(episode, jobs, chunksize=4)
    save_csv(ROOT / "results" / "check_e.csv", rows)
    for p in (1, 2, 3):
        separate, shared = ({(r["mass"], r["mu"], r["seed"]): r["success"] for r in rows
                             if r["method"] == f"E-s{p}" and r["shared_friction"] == s} for s in (False, True))
        print(f"E-s{p}: shared {sum(shared.values()) / len(shared):.3f}, separate {sum(separate.values()) / len(separate):.3f}",
              compare(separate, shared), flush=True)
