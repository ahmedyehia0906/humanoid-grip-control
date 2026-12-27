"""Roll out A, B and C with random box mass, hand and floor friction, start and squeeze, and save signals with labels."""
import argparse
import multiprocessing as mp
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from diagnose import Recorder  # noqa: E402
from harness import FLOOR_MU, BoxCarry, constant_squeeze  # noqa: E402
from qp_grip import QPGrip, QPParams, true_values  # noqa: E402
from signals import frame  # noqa: E402

env = None


def init_worker():
    global env
    env = BoxCarry()


def episode(i):
    rng = np.random.default_rng(i)
    mass, mu, floor_mu = rng.uniform(.5, 6), rng.uniform(.3, 1.2), rng.uniform(*FLOOR_MU)
    seed = 1 + i % 999  # development seeds only
    kind = i % 3
    if kind == 0:    # A: no added force
        grip = constant_squeeze(0)
    elif kind == 1:  # B: random constant squeeze
        grip = constant_squeeze(rng.uniform(0, 60))
    else:            # C: the QP, told a random mass and friction
        # Not the true ones: the estimator reads the commanded torques, which would then give the answer away.
        grip = QPGrip(true_values(rng.uniform(.5, 6), rng.uniform(.3, 1.2)),
                      replace(QPParams(), margin=rng.uniform(1, 2.5)))
    frames = []

    def record(e, k, out):
        frames.append(frame(e, k, out))
        return grip(e, k, out)

    rec = Recorder(env)
    env.run(mass, mu, seed, grip=record, on_step=rec, floor_mu=floor_mu)
    a = rec.arrays()
    steps = a["step"]
    first = env.grip_window[0]
    n = len(frames)                      # control steps inside the grip window
    ref = env.policy.refmotion
    ref_z = ref.body_pos_w[:, ref.body_names.index("mybox"), 2]
    lower = next(k for k in range(200, len(ref_z)) if ref_z[k] < ref_z.max() - .05)  # put-down starts

    lifted = a["box_z"] > a["box_z"][0] + .03
    sliding = ((a["slip_speed"][:, :2] > .1) & (a["normal"][:, :2] > 1)).any(1) & lifted & (steps < lower)
    slip = np.zeros(len(steps), bool)    # sliding for at least 3 control steps in a row
    for k in range(len(steps) - 2):
        if sliding[k:k + 3].all():
            slip[k:k + 3] = True
    lost = (steps >= first + 50) & (a["box_z"] - a["hand_z"] < -.3)
    lost_at = int(np.argmax(lost)) if lost.any() else len(steps)

    window = np.arange(first, first + n)
    soon = np.array([slip[k:k + 10].any() for k in window])  # slips within the next 0.2 s
    valid = window < lost_at             # after the box is gone there is nothing to estimate
    return dict(frames=np.array(frames), step=window, valid=valid, slip_soon=soon, slip_mask=valid & (window < lower),
                slipping=slip[window],
                squeeze=a["normal"][window - 1, :2],  # contact force of each arm when the frame was read
                mass=mass, mu=mu, floor_mu=floor_mu, seed=seed, kind=kind)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "data" / "episodes.npz"))
    args = ap.parse_args()
    start = time.time()
    with mp.get_context("spawn").Pool(args.workers, initializer=init_worker) as pool:
        eps = pool.map(episode, range(args.episodes), chunksize=4)
    out = {k: np.concatenate([e[k] for e in eps]) for k in ("frames", "step", "valid", "slip_soon", "slip_mask", "slipping", "squeeze")}
    out.update({k: np.array([e[k] for e in eps]) for k in ("mass", "mu", "floor_mu", "seed", "kind")})
    out["length"] = np.array([len(e["step"]) for e in eps])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out)
    print(f"{args.episodes} episodes, {len(out['step'])} frames, {time.time() - start:.0f} s")
    print("slip-soon share of labelled frames:", round(float(out["slip_soon"][out["slip_mask"]].mean()), 3))
