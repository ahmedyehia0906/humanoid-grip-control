"""Film one layout, or two decision rules on the same layout side by side.

    python v1/video.py media/v1.mp4 --seed 300063 --method planner
    python v1/video.py media/v1.mp4 --seed 300063 --method "ignore load" planner"""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from draw import Camera, say
from experiment import METHODS, RECORDS, SETTINGS, rules
from planner import load_records
from task import Task, random_layout, score


def film(seed, method, speed, size):
    """Frames of one run, its rows and its score."""
    settings, layout, state, frames = json.loads(SETTINGS.read_text()), random_layout(seed), dict(text="", n=0), []
    task = Task(offset=settings["offset"], truth=method.startswith("true"), log=lambda *a: state.update(text=say(*a)))
    camera = Camera(task.robot.s.m, layout["slots"], size)
    title = f"{method.capitalize()}, {speed}x speed, simulation"

    def on_step(robot):
        state["n"] += 1
        if state["n"] % (2 * speed) == 0:
            frames.append(camera.frame(robot.s.d, state["text"], title))
    task.robot.on_step = on_step
    rows = task.run(layout, rules(load_records(RECORDS), settings)[method])
    points = score(rows)
    frames += [camera.frame(task.robot.s.d, f"Finished: {points[1]} delivered, {points[2]} failed", title)] * 40
    camera.close()
    return frames, rows, points


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("path", type=Path)
    a.add_argument("--seed", type=int, default=300_063)
    a.add_argument("--method", choices=METHODS, nargs="+", default=["planner"])
    a.add_argument("--speed", type=int, default=4)
    a = a.parse_args()
    films = []
    for method in a.method:
        frames, rows, points = film(a.seed, method, a.speed, (800, 540) if len(a.method) > 1 else (960, 540))
        films.append(frames)
        print(method, points)
        for r in rows:
            print("  ", {k: r.get(k) for k in ("box", "mass", "mu", "est_mass", "est_mu", "slot", "outcome")})
    length = max(map(len, films))
    films = [f + [f[-1]] * (length - len(f)) for f in films]
    a.path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(a.path, fps=25, macro_block_size=1, quality=6) as out:
        for frames in zip(*films):
            out.append_data(np.hstack(frames))
