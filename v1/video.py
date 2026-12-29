"""Film one layout.  python v1/video.py media/v1.mp4 --seed 300000 --method planner [--speed 4]"""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio

from draw import Camera, say
from experiment import METHODS, RECORDS, SETTINGS, rules
from planner import load_records
from task import Task, random_layout, score


def film(path, seed, method, speed=4, title=""):
    settings, layout, state = json.loads(SETTINGS.read_text()), random_layout(seed), dict(text="", n=0)
    task = Task(offset=settings["offset"], truth=method.startswith("true"), log=lambda *a: state.update(text=say(*a)))
    camera = Camera(task.robot.s.m, layout["slots"])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(path, fps=25, macro_block_size=1, quality=7) as out:
        def on_step(robot):
            state["n"] += 1
            if state["n"] % (2 * speed) == 0:
                out.append_data(camera.frame(robot.s.d, state["text"], title))
        task.robot.on_step = on_step
        rows = task.run(layout, rules(load_records(RECORDS), settings)[method])
        for _ in range(25):
            out.append_data(camera.frame(task.robot.s.d, state["text"], title))
    camera.close()
    return rows, score(rows)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path")
    a.add_argument("--seed", type=int, default=300_000)
    a.add_argument("--method", choices=METHODS, default="planner")
    a.add_argument("--speed", type=int, default=4)
    a = a.parse_args()
    rows, points = film(a.path, a.seed, a.method, a.speed, f"{a.method}, layout {a.seed}, {a.speed}x speed, simulation")
    for r in rows:
        print({k: r.get(k) for k in ("box", "mass", "mu", "est_mass", "est_mu", "slot", "outcome")})
    print("score", points)
