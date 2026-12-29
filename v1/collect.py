"""Single carries with random weight, friction and distance: the data for the carry model.

    python v1/collect.py data/v1/carries.jsonl --runs 800 --first-seed 100000"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from task import REACH, Task, in_front, placing_pose, random_box

task = None


def carry(seed):
    """One box, already in front of the robot. One in five is put straight back, the others go to a random slot."""
    global task
    if task is None:
        settings = Path(__file__).resolve().parent / "settings.json"     # keep the landing offset of the pilot
        task = Task(offset=json.loads(settings.read_text())["offset"]) if settings.exists() else Task()
    rng = np.random.default_rng([seed, 0])
    box = random_box(rng, 0.)
    slot = (float(rng.uniform(1.2, 6.5)), float(rng.uniform(-2.2, 2.2)))
    back = bool(rng.random() < .2)
    layout = dict(seed=seed, boxes=[box], slots=dict(slot=slot))
    task.start(layout, (*in_front((box["x"], box["y"]), box["yaw"], -REACH - .8), box["yaw"]))
    status, lift = task.fetch(0)
    row = dict(seed=seed, mass=box["mass"], mu=box["mu"], floor_mu=box["floor_mu"], lifted=status == "lifted", action=None, outcome=status)
    if status == "lifted":
        row.update(est_mass=lift.mass, est_mu=lift.mu, action="back" if back else "carry")
        if back:
            row["outcome"] = task.put_back(0)
        else:
            t0 = task.robot.t
            row["expected_time"] = task.carry_time(task.robot.pose(), "slot", lift.mass, held=0)
            target = placing_pose(slot, lift.mass, task.offset)
            row["outcome"] = task.deliver(0, "slot", lift.mass)
            row["carry_time"] = task.robot.carried - t0
            row["rel"] = (task.robot.s.box_pose(0)[:2] - target[:2]).tolist()
        row["drop_speed"] = getattr(task.robot, "drop_speed", None)
    row["seconds"] = task.robot.t
    return row


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("out", type=Path)
    a.add_argument("--runs", type=int, default=800)
    a.add_argument("--first-seed", type=int, default=100_000)
    a.add_argument("--workers", type=int, default=6)
    a = a.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as pool, open(a.out, "w") as f:
        for i, row in enumerate(pool.imap_unordered(carry, range(a.first_seed, a.first_seed + a.runs)), 1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            if i % 50 == 0:
                print(i, "of", a.runs, flush=True)
