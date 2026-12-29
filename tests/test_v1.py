"""Tests of V1 that need no simulation, and one short run with it."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "v1"), str(ROOT / "src")]
import route  # noqa: E402
from planner import Planner, Rule, ignore_load, success_limit, weight_limits  # noqa: E402

WALKER = (ROOT / "models" / "walker" / "Walk.onnx").exists()


class Model:
    """Known chances: a light box always arrives, a heavy one only when the carry is short."""
    p_lift = 1.
    prior = np.array([[1., 1.], [4., 1.]])

    def carry(self, loads, time):
        loads = np.asarray(loads, float).reshape(-1, 2)
        return np.where((loads[:, 0] < 2) | (np.asarray(time) < 8), 1., .1)

    def back(self, loads):
        return np.ones(len(np.asarray(loads).reshape(-1, 2)))


NEAR_FAR = {"near1": 5., "far1": 15.}


def test_planner_saves_the_near_slot_for_a_heavy_box():
    planner = Planner(Model())
    assert planner.decide((1., 1.), NEAR_FAR, [NEAR_FAR])[0] == "far1"
    assert planner.decide((4., 1.), NEAR_FAR, [NEAR_FAR])[0] == "near1"
    assert planner.decide((4., 1.), {"far1": 15.}, [])[0] is None      # too risky: put it back


def test_value_by_hand():
    # One box to come, both slots free: always delivered. Only the far slot: half of the boxes, the others go back.
    V = Planner(Model()).value([NEAR_FAR], frozenset(NEAR_FAR))
    assert V[frozenset(NEAR_FAR)] == pytest.approx(1.)
    assert V[frozenset({"far1"})] == pytest.approx(.5)
    assert V[frozenset()] == 0


def test_simple_rules():
    assert ignore_load(True).decide((9, 1), NEAR_FAR, [NEAR_FAR])[0] == "far1"
    assert ignore_load(True).decide((9, 1), NEAR_FAR, [])[0] == "near1"      # last box: nothing to save the slot for
    rule = weight_limits(3., 2., True)
    assert [rule.decide((m, 1), NEAR_FAR, [NEAR_FAR])[0] for m in (1, 2.5, 4)] == ["far1", "near1", None]
    assert success_limit(Model(), .5, True).decide((4, 1), NEAR_FAR, [NEAR_FAR])[0] == "near1"
    assert Rule("never", lambda *_: False).decide((1, 1), NEAR_FAR, [])[0] is None


def test_route_goes_around_a_box():
    way = route.plan((0, 0), (4, 0), [(2, 0)])
    points, p = [], np.zeros(2)
    for c in way:
        points += [p + u * (c - p) for u in np.linspace(0, 1, 50)]
        p = c
    assert min(np.linalg.norm(np.array(points) - [2, 0], axis=1)) > .38
    assert len(route.plan((0, 0), (4, 0), [])) == 1
    assert route.plan((0, 0), (4, 0), [(4, 0)]) is None


@pytest.mark.skipif(not WALKER, reason="run v1/get_walker.py first")
def test_light_box_is_delivered_twice_with_the_same_result():
    from task import Task
    box = dict(mass=1.5, mu=.9, floor_mu=.8, x=0., y=0., yaw=0.)
    layout = dict(seed=1, boxes=[box], slots=dict(near1=(1.8, 0.)))
    task = Task()
    rows = [task.run(layout, ignore_load(True))[0] for _ in range(2)]
    assert rows[0]["outcome"] == "delivered"
    assert abs(rows[0]["est_mass"] - 1.5) < .4
    assert rows[0] == rows[1]
