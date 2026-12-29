"""Random layouts, and the loop that clears one layout: go, lift and weigh, decide, carry or put back, check."""
import numpy as np

import route
from planner import DROP_COST
from robot import REACH, Robot
from scene import wrap

MASS, MU, FLOOR_MU = (1.5, 4.5), (.45, 1.1), (.4, 1.2)
START = (-1.6, 0., 0.)
VIA = .55                     # the robot lines up this far behind the lifting pose, then walks straight in
TOLERANCE = .20               # a delivered box stands upright with its centre this close to the slot [m]
DROP_SPEED = 2.5              # sinking faster than this during the put-down counts as a drop [m/s]; the clip itself reaches 2


def random_box(rng, y):
    return dict(mass=float(rng.uniform(*MASS)), mu=float(rng.uniform(*MU)), floor_mu=float(rng.uniform(*FLOOR_MU)),
                x=float(rng.uniform(-.1, .1)), y=float(y + rng.uniform(-.15, .15)), yaw=float(rng.uniform(-.35, .35)))


def random_layout(seed, boxes=3):
    """Boxes in a line at x = 0, one near and two far slots in front of them."""
    rng = np.random.default_rng([seed, 0])
    ys = 1.5 * (np.arange(boxes) - (boxes - 1) / 2)
    slots = {"near1": (float(rng.uniform(1.6, 2.2)), float(rng.uniform(-.5, .5))),
             "far1": (float(rng.uniform(4., 6.)), float(rng.uniform(-1.6, -.9))),
             "far2": (float(rng.uniform(4., 6.)), float(rng.uniform(.9, 1.6)))}
    return dict(seed=int(seed), boxes=[random_box(rng, y) for y in ys], slots=slots)


def in_front(xy, yaw, forward, left=0.):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([xy[0] + c * forward - s * left, xy[1] + s * forward + c * left])


def lifting_pose(box):
    """Where the robot stands to lift a box seen at (x, y, yaw). The box looks the same from behind."""
    yaw = wrap(box[2]) if abs(wrap(box[2])) < np.pi / 2 else wrap(box[2] + np.pi)
    return np.array([*in_front(box[:2], yaw, -REACH), yaw])


def placing_pose(xy, mass, offset):
    """Where the robot stands so that a box of this weight lands on xy. It always faces +x."""
    forward, left = np.asarray(offset[0]) + np.asarray(offset[1]) * mass
    return np.array([*in_front(xy, 0., -forward, -left), 0.])


def free_times(layout, offset):
    """Carry times {slot: s} for every box, without other boxes in the way; used to tune the simple rules."""
    out = []
    for b in layout["boxes"]:
        pose, times = lifting_pose((b["x"], b["y"], b["yaw"])), {}
        for s, xy in layout["slots"].items():
            target = placing_pose(xy, 2.5, offset)
            times[s] = route.walk_time(pose, [in_front(target[:2], 0., -VIA), target[:2]], 0.)
        out.append(times)
    return out


class Task:
    """Runs one layout with one decision rule. offset: where the box lands relative to the robot (forward, left),
    as offset[0] + offset[1] * estimated mass."""

    def __init__(self, robot=None, offset=((.36, -.11), (.035, 0.)), truth=False, log=None):
        self.robot = robot or Robot()
        self.offset, self.truth, self.log = np.asarray(offset, float), truth, log or (lambda *_: None)

    def start(self, layout, pose=START):
        self.layout, self.free, self.rows = layout, dict(layout["slots"]), []
        self.robot.start(layout["boxes"], pose, layout["seed"])

    # --- geometry --------------------------------------------------------------------------------------------------

    def obstacles(self, held=None):
        return [self.robot.see_box(i) for i in range(len(self.layout["boxes"])) if i != held]

    def route_to(self, pose, target, held=None):
        """Corner points to target (x, y, yaw), arriving from behind. None if there is no way."""
        way = route.plan(pose, in_front(target[:2], target[2], -VIA), self.obstacles(held), held is not None)
        return way and [*way, target[:2]]

    def carry_time(self, pose, slot, mass, held):
        """Expected seconds to carry box `held` from pose to the slot, or None if there is no way."""
        target = placing_pose(self.layout["slots"][slot], mass, self.offset)
        way = self.route_to(pose, target, held)
        return way and route.walk_time(pose, way, target[2])

    def carry_times(self, pose, mass, held):
        times = {s: self.carry_time(pose, s, mass, held) for s in self.free}
        return {s: t for s, t in times.items() if t is not None}

    # --- one box ---------------------------------------------------------------------------------------------------

    def fetch(self, i):
        """Walk to box i and lift it."""
        r = self.robot
        target = lifting_pose(r.see_box(i))
        way = self.route_to(r.pose(), target)
        if way is None:
            return "unreachable", None
        why = r.walk_to(target, way[:-1])
        if why != "arrived":
            return why, None
        lift = r.lift(i)
        return ("fell" if r.fell else "lifted" if lift.ok else "not lifted"), lift

    def deliver(self, i, slot, mass):
        r = self.robot
        target = placing_pose(self.layout["slots"][slot], mass, self.offset)
        why = r.walk_to(target, (self.route_to(r.pose(), target, held=i) or [target[:2]])[:-1], tol=.04)
        if why == "dropped" or why == "fell":
            r.release()
            return why
        r.put_down()                     # after a timeout too: never open the arms on a held box
        return why if why == "timeout" else self.check(i, self.layout["slots"][slot])

    def put_back(self, i):
        self.robot.put_down()
        return self.check(i)

    def check(self, i, xy=None):
        """What became of box i after a put-down. xy: its slot, or None if it was only put back."""
        r = self.robot
        if r.fell:
            return "fell"
        if not r.s.box_upright(i) or r.drop_speed > DROP_SPEED:
            return "dropped"
        if xy is None:
            return "back"
        return "delivered" if np.linalg.norm(r.s.box_pose(i)[:2] - xy) < TOLERANCE else "misplaced"

    # --- whole layout ----------------------------------------------------------------------------------------------

    def run(self, layout, rule, order=None):
        self.start(layout)
        r, order = self.robot, list(range(len(layout["boxes"])) if order is None else order)
        for n, i in enumerate(order):
            box, t0 = layout["boxes"][i], r.t
            row = dict(box=i, mass=box["mass"], mu=box["mu"], slot=None)
            self.log("go", i)
            status, lift = self.fetch(i)
            if status == "lifted":
                row.update(est_mass=lift.mass, est_mu=lift.mu)
                times = self.carry_times(r.pose(), lift.mass, held=i)
                future = [self.carry_times(lifting_pose(r.see_box(j)), 2.5, held=j) for j in order[n + 1:]]
                slot, q = rule.decide((box["mass"], box["mu"]) if self.truth else (lift.mass, lift.mu), times, future)
                row.update(slot=slot, times=times, values={str(k): float(v) for k, v in q.items()})
                self.log("decide", i, lift, slot, q)
                if slot is None:
                    status = self.put_back(i)
                else:
                    self.free.pop(slot)
                    status = self.deliver(i, slot, lift.mass)
            elif not r.fell:
                r.release()
            row.update(outcome=status, seconds=r.t - t0)
            self.rows.append(row)
            self.log("done", i, status)
            if r.fell:
                break
        for row in self.rows:            # a delivered box that is knocked over or moved later does not count
            if row["outcome"] == "delivered":
                i = row["box"]
                there = np.linalg.norm(r.s.box_pose(i)[:2] - layout["slots"][row["slot"]]) < TOLERANCE
                row["outcome"] = "delivered" if there and r.s.box_upright(i) else "moved later"
        return self.rows


def score(rows):
    """Delivered boxes minus DROP_COST per failed carry (dropped, fell with it, misplaced, moved later, timed out).
    A box that was put back, or never lifted, counts 0. Returns (score, delivered, failed)."""
    good = sum(r["outcome"] == "delivered" for r in rows)
    bad = sum(r["outcome"] not in ("delivered", "back") and "est_mass" in r for r in rows)
    return good - DROP_COST * bad, good, bad
