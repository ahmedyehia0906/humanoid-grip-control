"""Tests of the realistic arm motors, the loads and the statistics of the arm test."""
import collections
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "v1"))
import mujoco  # noqa: E402
from arm_test import compare, run  # noqa: E402
from arms import WRIST, ArmRobot, LoadScene, Motor  # noqa: E402

WALKER = (ROOT / "models" / "walker" / "Walk.onnx").exists()


def arm(motor, angles, speed=0., kp=10.):
    """An ArmRobot without a simulation: the last joint angles are given, the target is zero, nothing else pushes."""
    r, d = ArmRobot.__new__(ArmRobot), SimpleNamespace(qpos=np.zeros(36), qvel=np.zeros(35))
    d.qpos[22:36], d.qvel[21:35] = angles[-1], speed
    r.s, r.motor, r.tick = SimpleNamespace(d=d, policy=SimpleNamespace(torque_limits=np.full(29, 1e9))), motor, 0
    r.states = collections.deque((np.full(14, a), np.full(14, speed)) for a in angles)
    r.seen, r.sent, r.late, r.active, r._first = collections.deque(), collections.deque(), collections.deque(), None, np.zeros(14)
    r.kp, r.kd, r.q0, r.gain, r.noise = np.full(14, kp), np.zeros(14), np.zeros(14), np.ones(14), np.random.default_rng(0)
    r._host = lambda: np.zeros(14)
    return r


CLEAN = dict(gain=(1., 1.), noise_q=0., noise_v=0.)


@pytest.mark.parametrize("delay", [0, 1, 3])
def test_the_motor_sees_angles_that_are_old_by_the_driver_delay(delay):
    angles = [.1, .2, .3, .4, .5]
    tau = arm(Motor(driver=delay, **CLEAN), angles)._arm_torque()
    assert np.allclose(tau, -10 * angles[-1 - delay])


def test_motor_torque_is_limited_and_falls_with_speed():
    m = Motor(driver=0, **CLEAN)
    still = abs(arm(m, [1.], kp=1e4)._arm_torque())
    with_motion = abs(arm(m, [1.], speed=-1., kp=1e4)._arm_torque())       # pushes in the direction of motion
    too_fast = abs(arm(m, [1.], speed=-50., kp=1e4)._arm_torque())
    assert np.allclose(still, np.where(WRIST, 8.6, 31.9))
    assert np.allclose(with_motion, np.where(WRIST, 4.8, 24.8))
    assert np.allclose(too_fast, 0)


def test_contents_move_only_when_they_are_free():
    moved = {}
    for slides in (True, False):
        s = LoadScene(slides=slides)
        s.load([dict(mass=2., mu=.8, floor_mu=1., x=0, y=0, yaw=0)], (-3, 0, 0), 1)
        s.m.opt.gravity[0] = 3.                     # the same as a tilted box; the inner friction holds only up to 1 m/s2
        for _ in range(200):
            mujoco.mj_step(s.m, s.d)
        moved[slides] = abs(s.d.qpos[s.inside[0]])
    assert moved[True] > .05
    assert moved[False] < .005


def test_paired_comparison_of_two_holds():
    cells = {"a": [1] * 6 + [1, 0], "b": [0] * 6 + [1, 0]}                 # six wins, no loss, two ties
    rows = [dict(seed=s, load="l", motor="m", hold=h, arrived=bool(x), lifted=True) for h, v in cells.items() for s, x in enumerate(v)]
    c = compare(rows, ("l", "m", "a"), ("l", "m", "b"))
    assert (c["n"], c["win"], c["loss"], c["diff"]) == (8, 6, 0, 75)
    assert c["p"] == pytest.approx(2 * .5 ** 6)                            # exact and two-sided


@pytest.mark.skipif(not WALKER, reason="run v1/get_walker.py first")
def test_the_lift_is_the_same_for_every_hold():
    """The lift must not depend on what an earlier robot did with the same scene."""
    jobs = [("real 5 ms", "V1 stiff"), ("real 5 ms", "V1 soft"), ("old test, 8 ms", "V1 stiff"), ("ideal", "V1 stiff"), ("real 5 ms", "V1 stiff")]
    rows = [run((3, "centred", *j)) for j in jobs]
    assert all(r["lifted"] for r in rows)
    assert len({r["est_mass"] for r in rows}) == 1
    assert rows[0] == rows[-1]
