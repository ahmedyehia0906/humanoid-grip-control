"""Carry model and decisions: after each lift, choose a free slot or put the box back.

score of a layout = delivered boxes - DROP_COST * dropped boxes. A box that is put back or never lifted scores 0."""
import json
import warnings
from itertools import combinations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

DROP_COST = 1.


def _logistic(X, y):
    if len(set(y)) < 2:      # one outcome only, or no data: a constant, kept away from 0 and 1
        p = (np.sum(y) + 1) / (len(y) + 2)
        return lambda Z: np.full(len(Z), p)
    model = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(),
                          LogisticRegression(C=1., max_iter=5000)).fit(X, y)

    def predict(Z):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return model.predict_proba(Z)[:, 1]
    return predict


class CarryModel:
    """P(delivered | load, expected carry time) and P(safely put back | load), fitted on recorded single carries.

    load: "both" (weight and friction) or "mass". values: "est" (what the robot measured) or "true"."""

    def __init__(self, records, load="both", values="est"):
        self.load, self.values = load, values
        lifted = [r for r in records if r["lifted"]]
        self.p_lift = len(lifted) / len(records)
        self.prior = np.array([self.pick(r) for r in lifted])     # loads the robot may meet next
        carried, back = [r for r in lifted if r["action"] == "carry"], [r for r in lifted if r["action"] == "back"]
        self._carry = _logistic(self._x([self.pick(r) for r in carried], [r["expected_time"] for r in carried]),
                                np.array([r["outcome"] == "delivered" for r in carried], int))
        self._back = _logistic(self._x([self.pick(r) for r in back]), np.array([r["outcome"] == "back" for r in back], int))

    def pick(self, r):
        """(mass, friction) from a record: the estimates, or the true values for the oracle."""
        return (r["est_mass"], r["est_mu"]) if self.values == "est" else (r["mass"], r["mu"])

    def _x(self, loads, time=None):
        loads = np.asarray(loads, float).reshape(-1, 2)
        cols = [loads[:, 0]] + ([loads[:, 1]] if self.load == "both" else [])
        if time is not None:
            cols.append(np.log(np.broadcast_to(time, len(loads)).astype(float)))
        return np.stack(cols, 1)

    def carry(self, loads, time):
        return self._carry(self._x(loads, time))

    def back(self, loads):
        return self._back(self._x(loads))


class Planner:
    """Finite-horizon dynamic program. Boxes that are still to come look alike, so their value is an average over the
    loads seen in the carry data; their distance to every slot is known and is used."""
    name = "planner"

    def __init__(self, model):
        self.model = model

    def value(self, future, free):
        """V[S] for every subset S of the free slots, before the next box is lifted.
        future: one {slot: expected carry time} per box to come, in order."""
        m, loads = self.model, self.model.prior
        sets = [frozenset(c) for k in range(len(free) + 1) for c in combinations(sorted(free), k)]
        V, back = {S: 0. for S in sets}, m.back(loads)
        for times in reversed(future):
            p = {s: m.carry(loads, times[s]) for s in free if s in times}
            new = {}
            for S in sets:
                q = [V[S] - (1 - back) * DROP_COST] + [p[s] - (1 - p[s]) * DROP_COST + V[S - {s}] for s in S if s in p]
                new[S] = m.p_lift * float(np.max(q, 0).mean()) + (1 - m.p_lift) * V[S]
            V = new
        return V

    def decide(self, load, times, future):
        """times: {free slot: expected carry time of this box}. Returns (slot or None, value of every option)."""
        free = frozenset(times)
        V = self.value(future, free)
        q = {None: V[free] - (1 - self.model.back([load])[0]) * DROP_COST}
        for s, t in times.items():
            p = self.model.carry([load], t)[0]
            q[s] = p - (1 - p) * DROP_COST + V[free - {s}]
        return max(q, key=q.get), q


class Rule:
    """A simple rule: take the first free slot that is allowed, else put the box back.

    allowed(load, slot, time) -> bool. Slots are tried farthest first, to save the near one for a difficult box, or
    nearest first. The last box always takes the nearest allowed slot, since there is nothing left to save it for."""

    def __init__(self, name, allowed, far_first=True):
        self.name, self.allowed, self.far_first = name, allowed, far_first

    def decide(self, load, times, future):
        order = sorted(times, key=times.get, reverse=self.far_first and bool(future))
        return next((s for s in order if self.allowed(load, s, times[s])), None), {}


def is_near(slot):
    return slot.startswith("near")


def ignore_load(far_first):
    return Rule("ignore load", lambda load, slot, time: True, far_first)


def weight_limits(near, far, far_first):
    """The heaviest box allowed per kind of slot."""
    return Rule("weight limits", lambda load, slot, time: load[0] < (near if is_near(slot) else far), far_first)


def success_limit(model, least, far_first):
    """The lowest predicted chance of success that is accepted, at the real distance of each slot."""
    return Rule("success limit", lambda load, slot, time: model.carry([load], time)[0] >= least, far_first)


def load_records(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
