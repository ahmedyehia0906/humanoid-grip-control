import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from diagnose import Recorder  # noqa: E402
from harness import FLOOR_MU, BoxCarry, constant_squeeze  # noqa: E402
from paired import compare  # noqa: E402
from qp_grip import QPParams, scheduled_squeeze, true_values  # noqa: E402


def test_floor_friction_depends_on_the_seed_only():
    env, seen = BoxCarry(), []
    for mass, mu, seed in [(1, .4, 7), (4, 1.0, 7), (1, .4, 8)]:
        env.reset(mass, mu, seed)
        seen.append(env.floor_mu)
        assert env.m.pair_friction[env.floor_pair][0] == env.floor_mu
        assert env.m.geom_friction[env.box_geom][0] == mu
    assert seen[0] == seen[1] != seen[2]
    assert all(FLOOR_MU[0] <= x <= FLOOR_MU[1] for x in seen)


def test_scheduled_squeeze():
    f = scheduled_squeeze(true_values(2, .5), QPParams(margin=1.5))(None, 0, None)
    assert np.allclose(f, [[1.5 * 2 * 9.81, 0, 0]] * 2)
    slipping = scheduled_squeeze(lambda *_: (2, .5, 1.0, None), QPParams(margin=1.0, slip_gain=.5))(None, 0, None)
    assert np.allclose(slipping, f)


def test_paired_comparison():
    a = {(m, 1, s): m < 3 for m in range(4) for s in range(10)}
    b = {(m, 1, s): m < 2 for m in range(4) for s in range(10)}
    r = compare(a, b)
    assert (r["wins"], r["losses"], r["difference"]) == (10, 0, .25)
    assert np.isclose(r["p"], 2 * .5 ** 10)


def test_squeeze_matches_the_label_of_the_estimator():
    env = BoxCarry()
    recorder, seen = Recorder(env), []

    def on_step(e, k):
        recorder(e, k)
        seen.append(e.squeeze())

    env.run(2, 1.0, 1, grip=constant_squeeze(30), on_step=on_step)
    assert np.allclose(seen, recorder.arrays()["normal"][:, :2])
    assert np.mean(seen[150:250]) > 40
