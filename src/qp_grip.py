"""Grip controller: a small QP that picks both hand forces at 50 Hz.

x = [f_L, f_R], each (inward, forward, up) in BoxCarry.hand_axes, in newtons.
These are the forces ADDED on top of the frozen policy, not the total contact forces. By default the wanted squeeze
is added in full. With total=True it is what both should reach together: the policy's own squeeze is subtracted first.
"""
import time
from dataclasses import dataclass, replace

import numpy as np
import osqp
from scipy import sparse

from harness import ARMS

G = 9.81


@dataclass
class QPParams:
    alpha: float = 0.0    # share of the box weight the added lift forces should carry
    margin: float = 1.75  # safety factor on the squeeze that friction alone would need
    n_min: float = 5.0    # [N] squeeze limits per hand
    n_max: float = 60.0
    w_s: float = 1.0      # total lift
    w_n: float = 1.0      # squeeze
    w_f: float = 0.01     # size of the forces
    w_d: float = 0.1      # change from the previous step
    over_limit: float = 1.0  # [Nm] allowed past an arm torque limit that the policy already exceeds
    slip_gain: float = 0.5   # method D: margin is multiplied by 1 + slip_gain * slip probability
    total: bool = False      # the wanted squeeze includes what the policy already applies
    smooth: float = 0.2      # total: weight of the newest value in the low-pass filter of the policy's squeeze


def desired_squeeze(mass, mu, p):
    """Two hands holding the weight by friction need mu * n >= m g / 2 each."""
    return p.margin * mass * G / (2 * mu)


def raise_margin(p, slip):
    """The settings p with the margin raised by the estimated slip probability."""
    return replace(p, margin=p.margin * (1 + p.slip_gain * slip))


def scheduled_squeeze(estimate, p):
    """The QP's desired squeeze applied directly: no torque limits, no smoothing. Pass as grip to BoxCarry.run."""
    def grip(env, k, out):
        mass, mu, slip, _ = estimate(env, k, out)
        n = np.clip(desired_squeeze(mass, mu, raise_margin(p, slip)), p.n_min, p.n_max)
        return np.array([[n, 0, 0], [n, 0, 0]])
    return grip


def build_qp(mass, mu, n_wanted, f_prev, torque_map, tau_policy, tau_max, p):
    """Return P, q, A, l, u for min 1/2 x'Px + q'x subject to l <= Ax <= u.

    n_wanted is the squeeze to add, one number or one per hand.
    torque_map is (14, 6): arm joint torques per unit of x (J^T R for both hands).
    """
    lift = np.array([0, 0, 1, 0, 0, 1.])                          # up_L + up_R
    normal = np.array([[1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0.]])  # picks inward_L, inward_R
    P = 2 * (p.w_s * np.outer(lift, lift) + p.w_n * normal.T @ normal + (p.w_f + p.w_d) * np.eye(6))
    q = -2 * (p.w_s * p.alpha * mass * G * lift
              + p.w_n * normal.T @ (np.ones(2) * n_wanted)
              + p.w_d * f_prev)

    # Linear friction pyramid: |forward| and |up| <= mu / sqrt(2) * inward, for each hand.
    c = mu / np.sqrt(2)
    friction = []
    for hand in (0, 3):
        for tangent in (1, 2):
            for sign in (1, -1):
                row = np.zeros(6)
                row[hand], row[hand + tangent] = -c, sign
                friction.append(row)

    # Arm torque limits. The policy alone often exceeds the 5 Nm wrist limit, which would leave no feasible
    # force at all, so a little more is always allowed (the simulator clips the torque anyway).
    low = np.minimum(-tau_max - tau_policy, -p.over_limit)
    high = np.maximum(tau_max - tau_policy, p.over_limit)

    A = np.vstack([friction, normal, torque_map])
    l = np.concatenate([np.full(8, -np.inf), [p.n_min] * 2, low])
    u = np.concatenate([np.zeros(8), [p.n_max] * 2, high])
    return P, q, A, l, u


def solve_qp(P, q, A, l, u):
    """Return the solution, or None if OSQP does not solve it."""
    solver = osqp.OSQP()
    solver.setup(sparse.csc_matrix(np.triu(P)), q, sparse.csc_matrix(A), l, u,
                 verbose=False, eps_abs=1e-4, eps_rel=1e-4)
    result = solver.solve(raise_error=False)
    return result.x if result.info.status == "solved" else None


class QPGrip:
    """Pass as grip to BoxCarry.run; make a new one for every episode.

    estimate(env, k, out) -> (mass, mu, slip probability, squeeze of each hand now). C returns the true values, D estimates them.
    """

    def __init__(self, estimate, params=QPParams()):
        self.estimate, self.p = estimate, params
        self.f = np.zeros(6)
        self.n_policy = None  # estimate of the policy's own squeeze per hand, used with total=True
        self.solve_times, self.infeasible = [], 0

    def __call__(self, env, k, out):
        d, limits = env.d, env.policy.torque_limits
        tau = (out.target_dof_pos - d.qpos[7:36]) * out.dof_kps - d.qvel[6:35] * out.dof_kds
        torque_map = np.hstack([env.force_to_torque(0), env.force_to_torque(1)])
        mass, mu, slip, n_now = self.estimate(env, k, out)
        wanted = desired_squeeze(mass, mu, raise_margin(self.p, slip))
        if self.p.total:
            # What the hands press now, minus what was added a moment ago, is the policy's own share.
            own = np.maximum(n_now - self.f[[0, 3]], 0)
            self.n_policy = own if self.n_policy is None else self.n_policy + self.p.smooth * (own - self.n_policy)
            wanted = wanted - self.n_policy
        wanted = np.clip(wanted, self.p.n_min, self.p.n_max)
        problem = build_qp(mass, mu, wanted, self.f, torque_map, tau[ARMS], limits[ARMS], self.p)
        start = time.perf_counter()
        x = solve_qp(*problem)
        self.solve_times.append(time.perf_counter() - start)
        if x is None:  # keep the previous force, scaled down
            self.infeasible += 1
            x = .8 * self.f
        self.f = x
        return x.reshape(2, 3)


def true_values(mass, mu):
    """The estimate used by method C."""
    return lambda env, k, out: (mass, mu, 0.0, env.squeeze() if env else None)
