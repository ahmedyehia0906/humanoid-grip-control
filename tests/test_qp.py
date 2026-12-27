import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qp_grip import QPParams, build_qp, desired_squeeze, solve_qp  # noqa: E402

TAU_MAX = np.tile([25, 25, 25, 25, 5, 5, 5.], 2)


def test_solutions_respect_the_constraints_on_random_states():
    rng, p, tol = np.random.default_rng(0), QPParams(), 1e-2
    solved = 0
    for _ in range(300):
        mass, mu = rng.uniform(.5, 6), rng.uniform(.3, 1.2)
        torque_map = rng.normal(0, .15, (14, 6))
        tau = rng.uniform(-1.3, 1.3, 14) * TAU_MAX  # some joints start beyond their limit
        x = solve_qp(*build_qp(mass, mu, rng.uniform(5, 60), rng.uniform(-10, 40, 6), torque_map, tau, TAU_MAX, p))
        if x is None:
            continue
        solved += 1
        for n, forward, up in x.reshape(2, 3):
            assert p.n_min - tol <= n <= p.n_max + tol
            assert max(abs(forward), abs(up)) <= mu / np.sqrt(2) * n + tol
        total = tau + torque_map @ x
        assert np.all(total <= np.maximum(TAU_MAX, tau + p.over_limit) + tol)
        assert np.all(total >= np.minimum(-TAU_MAX, tau - p.over_limit) - tol)
    assert solved > 100  # random torques are far harsher than real states


def test_zero_tau_and_slack_limits_give_the_wanted_forces():
    p = QPParams(alpha=.3, margin=1.0, w_f=0, w_d=0)
    x = solve_qp(*build_qp(3.0, 1.0, desired_squeeze(3.0, 1.0, p), np.zeros(6), np.zeros((14, 6)), np.zeros(14), TAU_MAX, p))
    assert np.allclose(x[[0, 3]], 3 * 9.81 / 2, atol=.05)
    assert np.isclose(x[2] + x[5], .3 * 3 * 9.81, atol=.05)
