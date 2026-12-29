"""Compare decision rules on the same random layouts.

    python v1/experiment.py offset data/v1/pilot.jsonl                -> v1/settings.json (landing offset, from a pilot)
    python v1/experiment.py fit data/v1/carries.jsonl                 -> adds the settings of the simple rules
    python v1/experiment.py run data/v1/test.jsonl --first-seed 300000 --layouts 300
    python v1/experiment.py report data/v1/test.jsonl"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from planner import DROP_COST, CarryModel, Planner, ignore_load, load_records, success_limit, weight_limits
from task import MASS, Task, free_times, random_layout, score

HERE = Path(__file__).resolve().parent
SETTINGS, RECORDS = HERE / "settings.json", HERE / "carries.jsonl"
METHODS = ("ignore load", "weight limits", "success limit", "planner", "planner, weight only",
           "true values", "true values, weight only")
_task, _rules = None, None


def tune(records, model, offset, layouts=2000, seed=0):
    """Best settings of the simple rules, on simulated layouts whose outcomes follow the carry model.
    They use the same model, estimates and distances as the planner, so only the decision differs."""
    rng, slots = np.random.default_rng(seed), ("near1", "far1", "far2")
    T = np.array([[[t[s] for s in slots] for t in free_times(random_layout(400_000 + i), offset)] for i in range(layouts)])
    loads = model.prior[rng.integers(len(model.prior), size=(layouts, 3))]
    lifted = rng.random((layouts, 3)) < model.p_lift
    P = np.stack([model.carry(loads.reshape(-1, 2), T[:, :, k].ravel()).reshape(layouts, 3) for k in range(3)], -1)
    back = (model.back(loads.reshape(-1, 2)) - 1).reshape(layouts, 3) * DROP_COST
    rows = np.arange(layouts)

    def mean_score(allowed, far_first):
        free, total = np.ones((layouts, 3), bool), np.zeros(layouts)
        for i in range(3):
            ok = allowed[:, i] & free & lifted[:, i, None]
            key = np.where(ok, T[:, i] if not far_first or i == 2 else -T[:, i], np.inf)
            k, go = key.argmin(1), ok.any(1)
            p = P[rows, i, k]
            total += np.where(go, p - (1 - p) * DROP_COST, back[:, i] * lifted[:, i])
            free[rows[go], k[go]] = False
        return total.mean()

    grid = [*np.linspace(MASS[0], MASS[1], 31)[1:], 99.]
    near = np.array([True, False, False])
    weight = max((mean_score(np.where(near, loads[:, :, :1] < a, loads[:, :, :1] < b), f), a, b, f)
                 for a in grid for b in grid for f in (True, False))
    success = max((mean_score(P >= c, f), c, f) for c in np.linspace(0, .98, 50) for f in (True, False))
    order = max((mean_score(np.ones_like(P, bool), f), f) for f in (True, False))
    return dict(weight_limits=[float(weight[1]), float(weight[2]), bool(weight[3])],
                success_limit=[float(success[1]), bool(success[2])], ignore_load=[bool(order[1])])


def fit_offset(records):
    """Where a put-down box lands relative to the robot, as a line in the estimated mass."""
    placed = [r for r in records if r["outcome"] in ("delivered", "misplaced")]
    X = np.array([[1, r["est_mass"]] for r in placed])
    return np.linalg.lstsq(X, np.array([r["rel"] for r in placed]), rcond=None)[0].tolist()


def rules(records, settings):
    both = CarryModel(records)
    return {"ignore load": ignore_load(*settings["ignore_load"]),
            "weight limits": weight_limits(*settings["weight_limits"]),
            "success limit": success_limit(both, *settings["success_limit"]),
            "planner": Planner(both),
            "planner, weight only": Planner(CarryModel(records, load="mass")),
            "true values": Planner(CarryModel(records, values="true")),
            "true values, weight only": Planner(CarryModel(records, load="mass", values="true"))}


def episode(job):
    global _task, _rules
    seed, method = job
    if _task is None:
        settings = json.loads(SETTINGS.read_text())
        _task, _rules = Task(offset=settings["offset"]), rules(load_records(RECORDS), settings)
    _task.truth = method.startswith("true")
    layout = random_layout(seed)
    rows = _task.run(layout, _rules[method])
    points, good, bad = score(rows)
    return dict(seed=seed, method=method, score=points, delivered=good, failed=bad, fell=_task.robot.fell,
                seconds=_task.robot.t, slots=layout["slots"], rows=rows)


def table(results):
    """{method: array of scores}, in seed order, for the seeds that every method has."""
    by = {}
    for r in results:
        by.setdefault(r["method"], {})[r["seed"]] = r
    seeds = sorted(set.intersection(*(set(v) for v in by.values())))
    return {m: [by[m][s] for s in seeds] for m in METHODS if m in by}


def report(results, draws=10_000):
    data = table(results)
    S = {m: np.array([r["score"] for r in v]) for m, v in data.items()}
    n = len(next(iter(S.values())))
    pick = np.random.default_rng(0).integers(n, size=(draws, n))
    top = S["true values"].mean()
    lines = [f"{n} layouts per method", f"{'method':26s} score  % true   delivered  failed  falls"]
    for m, v in data.items():
        lines.append(f"{m:26s} {S[m].mean():5.2f}  {100 * S[m].mean() / top:7.0f}  {np.mean([r['delivered'] for r in v]):9.2f}"
                     f"  {np.mean([r['failed'] for r in v]):6.2f}  {sum(r['fell'] for r in v):5d}")
    for a, b in (("planner", "weight limits"), ("planner", "success limit"), ("planner", "ignore load"),
                 ("planner", "planner, weight only"), ("true values", "true values, weight only"), ("true values", "planner")):
        if a in S and b in S:
            points = 100 * (S[a][pick].mean(1) - S[b][pick].mean(1)) / S["true values"][pick].mean(1)
            lo, hi = np.percentile(points, [2.5, 97.5])
            lines.append(f"{a} - {b}: {100 * (S[a].mean() - S[b].mean()) / top:+.1f} points, 95% interval {lo:+.1f} to {hi:+.1f}")
    return "\n".join(lines)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=("offset", "fit", "run", "report"))
    a.add_argument("path", type=Path)
    a.add_argument("--layouts", type=int, default=300)
    a.add_argument("--first-seed", type=int, default=300_000)
    a.add_argument("--workers", type=int, default=6)
    a.add_argument("--methods", nargs="*", default=METHODS)
    a = a.parse_args()
    if a.what == "offset":
        SETTINGS.write_text(json.dumps(dict(offset=fit_offset(load_records(a.path))), indent=1) + "\n")
        print(SETTINGS.read_text())
    elif a.what == "fit":
        records, settings = sorted(load_records(a.path), key=lambda r: r["seed"]), json.loads(SETTINGS.read_text())
        RECORDS.write_text("".join(json.dumps(r) + "\n" for r in records))
        settings.update(tune(records, CarryModel(records), settings["offset"]))
        SETTINGS.write_text(json.dumps(settings, indent=1) + "\n")
        print(SETTINGS.read_text())
    elif a.what == "run":
        a.path.parent.mkdir(parents=True, exist_ok=True)
        done = {(r["seed"], r["method"]) for r in load_records(a.path)} if a.path.exists() else set()
        jobs = [(s, m) for s in range(a.first_seed, a.first_seed + a.layouts) for m in a.methods if (s, m) not in done]
        with Pool(a.workers) as pool, open(a.path, "a") as f:
            for i, r in enumerate(pool.imap_unordered(episode, jobs), 1):
                f.write(json.dumps(r) + "\n")
                f.flush()
                if i % 50 == 0:
                    print(i, "of", len(jobs), flush=True)
    else:
        print(report(load_records(a.path)))
