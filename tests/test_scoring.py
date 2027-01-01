"""What counts as success, who sees the true load, and the statistics behind the published tables. No walking policy needed."""
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "v1"), str(ROOT / "src"), str(ROOT / "scripts")]
from estimator import learned_values  # noqa: E402
from experiment import fit_offset, report  # noqa: E402
from harness import BoxCarry  # noqa: E402
from make_results import wilson  # noqa: E402
from planner import CarryModel  # noqa: E402
from qp_grip import QPGrip, QPParams  # noqa: E402
from robot import Lift  # noqa: E402
from task import Task, score  # noqa: E402

# --- part 2 ----------------------------------------------------------------------------------------------------------


def test_score_of_a_layout():
    felt = dict(est_mass=2.)
    rows = [dict(outcome="delivered", **felt), dict(outcome="dropped", **felt), dict(outcome="back", **felt), dict(outcome="not lifted")]
    assert score(rows) == (0, 1, 1)
    assert score([dict(outcome=o, **felt) for o in ("dropped", "fell", "misplaced", "moved later", "timeout")]) == (-5, 0, 5)


class FakeRobot:
    """Stands still and puts every box `miss` metres beside its slot."""

    def __init__(self, miss=0., upright=True, drop_speed=1.5):
        self.t, self.fell, self.drop_speed = 0., False, drop_speed
        self.s = SimpleNamespace(box_pose=lambda i: np.array([1. + miss, 0., 0.]), box_upright=lambda i: upright)

    def pose(self):
        return np.zeros(3)

    def see_box(self, i):
        return np.zeros(3)


@pytest.mark.parametrize("robot, outcome", [
    (dict(miss=.15), "delivered"), (dict(miss=.25), "misplaced"), (dict(upright=False), "dropped"), (dict(drop_speed=3.), "dropped")])
def test_a_box_counts_as_delivered_only_upright_slow_and_within_20_cm(robot, outcome):
    assert Task(FakeRobot(**robot)).check(0, np.array([1., 0.])) == outcome


@pytest.mark.parametrize("truth, seen", [(False, (2.6, .7)), (True, (2., .9))])
def test_only_the_reference_methods_see_the_true_load(truth, seen):
    loads = []
    rule = SimpleNamespace(decide=lambda load, times, future: (loads.append(load), (None, {}))[1])
    task = Task(FakeRobot(), truth=truth)
    task.start = lambda layout: vars(task).update(rows=[], layout=layout, free=dict(layout["slots"]))
    task.fetch = lambda i: ("lifted", Lift(True, 2.6, .7))
    task.carry_times = lambda *a, **k: {"near1": 5.}
    task.put_back = lambda i: "back"
    task.run(dict(boxes=[dict(mass=2., mu=.9)], slots=dict(near1=(1., 0.))), rule)
    assert loads == [seen]


def test_the_carry_model_learns_from_what_the_robot_felt():
    rng = np.random.default_rng(0)
    records = [dict(lifted=True, mass=1., mu=1., est_mass=float(m), est_mu=.5, expected_time=10., action=a, outcome=o)
               for m in rng.uniform(1.5, 4.5, 20) for a, o in (("carry", "delivered"), ("carry", "dropped"), ("back", "back"))]
    assert np.allclose(CarryModel(records).prior[:, 1], .5)
    assert np.allclose(CarryModel(records, values="true").prior, 1.)


def test_landing_offset_has_the_right_sign_and_slope():
    records = [dict(outcome="delivered", est_mass=m, rel=[.28 + .04 * m, -.1]) for m in (1.5, 2.5, 4.)]
    assert np.allclose(fit_offset(records), [[.28, -.1], [.04, 0.]])


def test_report_compares_methods_on_the_same_layouts():
    """Two methods with the same score on every layout differ by exactly nothing, however much the layouts differ."""
    scores = np.random.default_rng(0).integers(1, 4, 50)
    results = [dict(seed=s, method=m, score=float(x), delivered=0, failed=0, fell=False)
               for m in ("planner", "weight limits", "true values") for s, x in enumerate(scores)]
    line = next(x for x in report(results, draws=500).splitlines() if x.startswith("planner - weight limits"))
    assert [float(x) for x in re.findall(r"[+-]\d+\.\d", line)] == [0., 0., 0.]


# --- part 1 ----------------------------------------------------------------------------------------------------------

UP = np.eye(3).ravel()


@pytest.mark.parametrize("height, distance, success", [(.6, 1.5, True), (.2, 1.5, False), (.6, .5, False)])
def test_success_needs_the_box_held_and_moved(height, distance, success):
    env = BoxCarry.__new__(BoxCarry)
    env.task, env.fell, env.pelvis, env.box, env.x0 = "box", False, 0, 1, 0.
    env.d = SimpleNamespace(xpos=np.array([[0, 0, .75], [distance, 0, .2]]), xmat=np.array([UP, UP]))
    env.box_z = [.6] * 200 + [height] * 100 + [.2] * 50
    assert env.result()["success"] is success


@pytest.mark.parametrize("mu, slip, newtons", [(.5, 0., 34.3), (.5, 1., 51.5), (1., 0., 17.2)])
def test_the_qp_squeezes_harder_for_slippery_and_slipping_boxes(mu, slip, newtons):
    env = SimpleNamespace(d=SimpleNamespace(qpos=np.zeros(36), qvel=np.zeros(35)), force_to_torque=lambda a: np.zeros((14, 3)),
                          policy=SimpleNamespace(torque_limits=np.full(29, 25.)))
    out = SimpleNamespace(target_dof_pos=np.zeros(29), dof_kps=np.zeros(29), dof_kds=np.zeros(29))
    f = QPGrip(lambda *_: (2., mu, slip, None), QPParams(w_f=0, w_d=0))(env, 0, out)
    assert np.allclose(f[:, 0], newtons, atol=.2)


def test_the_main_method_feels_the_load_and_carries_it():
    """One carry of 3 kg at friction 1.0 with method D and its trained estimator."""
    estimate, seen = learned_values(ROOT / "models" / "estimator.pt", 1), []
    grip = QPGrip(lambda *a: (seen.append(estimate(*a)), seen[-1])[1])
    assert BoxCarry().run(3., 1., 1, grip=grip)["success"]
    mass, mu = np.median([x[:2] for x in seen[len(seen) // 2:]], axis=0)
    assert abs(mass - 3.) < .6 and abs(mu - 1.) < .25


def test_wilson_interval():
    assert wilson(8, 10) == pytest.approx((.4902, .9433), abs=1e-4)
