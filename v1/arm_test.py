"""Same lifted box, different arms: compares ways to hold the box with realistic motors.

    python v1/arm_test.py run data/v1/arms.jsonl --plan tune|test|driver --first-seed 700000 --seeds 40
    python v1/arm_test.py report data/v1/arms.jsonl"""
import argparse
import json
from collections import defaultdict
from math import comb
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from arms import DT, HOLDS, IDEAL, SOFT, WRIST, ArmRobot, Hold, LoadScene, Motor
from robot import REACH
from task import Task, in_front

LOADS = {"centred": {}, "off-centre": dict(shift=(0, .05)), "forward": dict(shift=(.04, 0)), "sliding": dict(slides=True),
         "narrow": dict(width=.32), "wide": dict(width=.40)}
MOTORS = {"ideal": IDEAL, "real 0 ms": Motor(command=0, state=0), "real 5 ms": Motor(), "real 20 ms": Motor(command=20), "real 60 ms": Motor(command=60),
          "old test, 8 ms": Motor(whole=8)}
# Added after the test: how slow may the motor's own loop be?
DRIVER = {f"driver {n} ms": Motor(driver=n) for n in (2, 3, 4)}
DRIVER |= {f"driver {n} ms, slippery": Motor(driver=n, friction=.1, viscous=0.) for n in (1, 2, 4)}
OLD, NEW = "V1 stiff", "two contacts"
P = dict(feel=True, points=True)
TUNE = {"V1 stiff": HOLDS["V1 stiff"], "hardware gains": HOLDS["hardware gains"], "one contact 50": Hold(**SOFT, feel=True), "one contact": HOLDS["one contact"],
        "one contact 80": Hold(**SOFT, feel=True, least=80), "two contacts 50": Hold(**P), "two contacts": HOLDS["two contacts"],
        "two contacts 80": Hold(**P, least=80, front=30), "two contacts, side known": Hold(**P, least=65, front=25, side=True)}
OFFSET = json.loads((Path(__file__).resolve().parent / "settings.json").read_text())["offset"]
scenes = {}


def plan(name):
    if name == "tune":
        return [(load, "real 5 ms", h) for load in ("centred", "sliding", "off-centre") for h in TUNE]
    if name == "driver":
        return [("centred", m, h) for m in DRIVER for h in (OLD, "hardware gains") if h == OLD or "slip" not in m]
    return [("centred", m, OLD) for m in MOTORS] + [("centred", m, NEW) for m in ("real 5 ms", "real 20 ms", "real 60 ms")] + \
           [("centred", "real 5 ms", h) for h in ("V1 soft", "hardware gains", "one contact")] + \
           [(load, "real 5 ms", h) for load in ("off-centre", "forward", "sliding") for h in (OLD, NEW)] + \
           [(load, "real 5 ms", OLD) for load in ("narrow", "wide")]


def run(job):
    seed, load, motor, hold = job
    assert not 300_000 <= seed < 300_400, "test layouts of V1"
    scene = scenes.setdefault(load, LoadScene(**LOADS[load]))
    rng = np.random.default_rng([seed, 7])
    box = dict(mass=float(rng.uniform(2., 3.5)), mu=float(rng.uniform(.6, 1.1)), floor_mu=float(rng.uniform(.4, 1.2)), x=0., y=0., yaw=0.)
    r = ArmRobot(scene, HOLDS.get(hold) or TUNE[hold], {**MOTORS, **DRIVER}[motor])
    task = Task(r, offset=OFFSET)
    slot = (3.5, float(rng.uniform(-1., 1.)))
    task.start(dict(seed=seed, boxes=[box], slots=dict(slot=slot)), (*in_front((0, 0), 0, -REACH - .8), 0.))
    status, lift = task.fetch(0)
    row = dict(seed=seed, load=load, motor=motor, hold=hold, mass=box["mass"], mu=box["mu"], lifted=r.switched, arrived=False, end=status)
    if not r.switched:
        return row
    row.update(est_mass=r.felt.mass, est_mu=r.felt.mu)
    if status == "lifted":
        row["end"] = task.deliver(0, "slot", lift.mass)
        row["arrived"] = r.arrived
    x = np.array(r.trace)
    held = x[:, 2] > x[0, 2] - .15                 # until the box is lost
    x = x[:len(x) if held.all() else int(np.argmin(held))]
    dt = .002 if motor == "ideal" else DT
    late = x[int(1 / dt):]                         # after the first second
    if len(late) * dt < 1:
        return row
    v, tau = late[:, 7:21], late[:, 21:35]
    k = int(.1 / dt)                               # what is left after a 0.2 s moving average: shaking faster than about 5 Hz
    fast = v - np.stack([np.convolve(c, np.ones(2 * k + 1) / (2 * k + 1), "same") for c in v.T], 1)
    rms = np.sqrt((tau ** 2).mean(0))
    row.update(big=float(rms[~WRIST].max()), wrist=float(rms[WRIST].max()), heat=float((rms ** 2).sum()), shake=float(np.sqrt((fast[k:-k] ** 2).mean(0)).max()),
               sag=float(100 * (x[0, 2] - late[:, 2].min())), tilt=float(np.degrees(np.arccos(np.clip(np.median(late[:, 3]), -1, 1)))),
               press=late[:, 5:7].mean(0).tolist(), full=float(late[:, 4].mean()), seconds=len(x) * dt)
    return row


def compare(rows, a, b, draws=10_000):
    """Arrived with a minus arrived with b, over seeds whose box was lifted in both. Points, 95% bootstrap, exact McNemar."""
    get = lambda c: {r["seed"]: r["arrived"] for r in rows if (r["load"], r["motor"], r["hold"]) == c and r["lifted"]}
    x, y = get(a), get(b)
    seeds = sorted(x.keys() & y.keys())
    d = np.array([int(x[s]) - int(y[s]) for s in seeds])
    pick = np.random.default_rng(0).integers(len(d), size=(draws, len(d)))
    lo, hi = np.percentile(100 * d[pick].mean(1), [2.5, 97.5])
    win, loss = int((d > 0).sum()), int((d < 0).sum())
    n = win + loss
    p = min(1., 2 * sum(comb(n, i) for i in range(min(win, loss) + 1)) / 2 ** n) if n else 1.
    return dict(n=len(d), diff=100 * d.mean(), lo=lo, hi=hi, win=win, loss=loss, p=p)


def report(rows):
    cells = defaultdict(list)
    for r in rows:
        cells[r["load"], r["motor"], r["hold"]].append(r)
    lifts = defaultdict(set)
    for r in rows:
        lifts[r["load"], r["seed"]].add(r.get("est_mass"))
    print("lifts that differ between holds of the same box (must be 0):", sum(len(v) > 1 for v in lifts.values()), "\n")
    print(f"{'load':11s}{'motors':22s}{'hold':18s} lifted arrived deliv | big Nm wrist Nm heat  shake  sag cm tilt press   full  kg error")
    for (load, motor, hold), v in cells.items():
        up = [r for r in v if r["lifted"]]
        q = [r for r in up if "big" in r]
        med = lambda k: np.median([r[k] for r in q]) if q else np.nan
        print(f"{load:11s}{motor:22s}{hold:18s} {len(up):3d}/{len(v):<3d}  {sum(r['arrived'] for r in up):3d}   {sum(r['end'] == 'delivered' for r in up):3d}  |"
              f" {med('big'):5.1f}  {med('wrist'):5.1f}  {med('heat'):5.0f}  {med('shake'):5.2f}  {med('sag'):5.1f}  {med('tilt'):4.1f}"
              f"  {np.median([np.mean(r['press']) for r in q]) if q else np.nan:4.0f}  {med('full'):5.2f}  {np.mean([r['est_mass'] - r['mass'] for r in up]) if up else np.nan:+.2f}")
    print()
    real = "real 5 ms"
    for title, a, b in (("Q1 realistic motors against ideal ones, V1 hold", ("centred", real, OLD), ("centred", "ideal", OLD)),
                        ("Q2 two contacts against V1, centred", ("centred", real, NEW), ("centred", real, OLD)),
                        ("Q3 two contacts against V1, sliding", ("sliding", real, NEW), ("sliding", real, OLD)),
                        ("   two contacts against V1, off-centre", ("off-centre", real, NEW), ("off-centre", real, OLD)),
                        ("   two contacts against V1, forward", ("forward", real, NEW), ("forward", real, OLD)),
                        ("   two contacts against one", ("centred", real, NEW), ("centred", real, "one contact")),
                        ("   V1 hold, sliding against centred", ("sliding", real, OLD), ("centred", real, OLD)),
                        ("   V1 hold, off-centre against centred", ("off-centre", real, OLD), ("centred", real, OLD)),
                        ("   V1 hold, forward against centred", ("forward", real, OLD), ("centred", real, OLD)),
                        ("   V1 hold, 60 ms against 5 ms", ("centred", "real 60 ms", OLD), ("centred", real, OLD)),
                        ("   two contacts, 60 ms against 5 ms", ("centred", "real 60 ms", NEW), ("centred", real, NEW)),
                        ("   old 8 ms test against real 5 ms", ("centred", "old test, 8 ms", OLD), ("centred", real, OLD))):
        if a in cells and b in cells:
            c = compare(rows, a, b)
            print(f"{title:50s} {c['diff']:+6.1f} points ({c['lo']:+.1f} to {c['hi']:+.1f}), n {c['n']}, better {c['win']}, worse {c['loss']}, p {c['p']:.2g}")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=("run", "report"))
    a.add_argument("path", type=Path)
    a.add_argument("--plan", default="test")
    a.add_argument("--first-seed", type=int, default=700_000)
    a.add_argument("--seeds", type=int, default=40)
    a.add_argument("--workers", type=int, default=10)
    a = a.parse_args()
    if a.what == "run":
        a.path.parent.mkdir(parents=True, exist_ok=True)
        old = {(r["seed"], r["load"], r["motor"], r["hold"]) for r in map(json.loads, open(a.path))} if a.path.exists() else set()
        jobs = [(s, *c) for s in range(a.first_seed, a.first_seed + a.seeds) for c in plan(a.plan)]
        jobs = [j for j in jobs if j not in old]
        with Pool(a.workers) as pool, open(a.path, "a") as f:
            for i, row in enumerate(pool.imap_unordered(run, jobs), 1):
                f.write(json.dumps(row) + "\n")
                f.flush()
                if i % 50 == 0:
                    print(i, "of", len(jobs), flush=True)
    else:
        report([json.loads(line) for line in open(a.path)])
