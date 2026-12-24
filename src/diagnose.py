"""Record what the hands, arms and box do during one episode (simulator truth, for analysis only)."""
import mujoco
import numpy as np

from harness import ARMS


class Recorder:
    """Pass as on_step to BoxCarry.run. Contact forces are sampled once per 50 Hz control step."""

    def __init__(self, env):
        m = env.m
        name = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
        self.side = {}   # robot body id -> 0 (left arm), 1 (right arm) or 2 (rest of the robot)
        for b in range(1, m.nbody):
            if m.body_rootid[b] != env.pelvis:
                continue
            a, side = b, 2
            while a > 0:
                if name(a).endswith("shoulder_pitch_link"):
                    side = 0 if name(a).startswith("left") else 1
                a = m.body_parentid[a]
            self.side[b] = side
        self.rows, self.touching = [], set()

    def __call__(self, env, k):
        m, d = env.m, env.d
        normal, tangential, slip, wrench = np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(6)
        jac = np.zeros((3, m.nv))
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if env.box not in (b1, b2):
                continue
            other = b2 if b1 == env.box else b1
            if other not in self.side:
                continue
            mujoco.mj_contactForce(m, d, i, wrench)
            s = self.side[other]
            normal[s] += wrench[0]
            tangential[s] += np.hypot(wrench[1], wrench[2])
            mujoco.mj_jac(m, d, jac, None, c.pos, env.box)
            v = jac @ d.qvel
            mujoco.mj_jac(m, d, jac, None, c.pos, other)
            v -= jac @ d.qvel  # velocity of the box relative to the robot at this contact
            n = c.frame[:3]
            slip[s] += wrench[0] * np.linalg.norm(v - (v @ n) * n)
            if wrench[0] > 1:
                self.touching.add(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, other))
        limits = env.policy.torque_limits[ARMS]
        self.rows.append(dict(
            step=k,
            normal=normal, tangential=tangential,
            slip_speed=slip / np.maximum(normal, 1e-9),  # force-weighted over the contacts
            box_z=d.xpos[env.box][2],
            hand_z=(d.xpos[env.hands[0]][2] + d.xpos[env.hands[1]][2]) / 2,
            saturated=np.abs(d.ctrl[ARMS]) >= .99 * limits,
            upright=d.xmat[env.pelvis].reshape(3, 3)[2, 2],
        ))

    def arrays(self):
        return {key: np.array([r[key] for r in self.rows]) for key in self.rows[0]}
