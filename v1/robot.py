"""Skills of the robot: walk, lift and weigh, carry, put down. Every skill reports what happened.

The box policy is HAIC's and the walking policy is NVIDIA's GR00T decoupled walker; both stay frozen. Box and robot
positions come from the simulator, with small noise. True weight and friction never leave the simulator: the robot only
has the estimator's values."""
import collections
from dataclasses import dataclass

import mujoco
import numpy as np

from scene import H, REPO, Scene, wrap
from weigh import Weigher, record
from utils.math_utils import quat_rotate_inverse_xyzw
from utils.sim import get_obs_from_mujoco

LEGS = slice(0, 15)              # legs and waist, driven by the walker
WALK_KP = np.array([150, 150, 150, 200, 40, 40] * 2 + [250] * 3, float)
WALK_KD = np.array([2, 2, 2, 4, 2, 2] * 2 + [5] * 3, float)
WALK_POSE = np.array([-.1, 0, 0, .3, -.2, 0] * 2 + [0] * 3, float)
SQUEEZE = 40.                    # N per hand
ARM_GAIN = 10.                   # stiffness of the arm hold, relative to HAIC's gains
# Steps of the HAIC clip. It begins with the feet 41 cm apart and draws them in; after a walk they are already 25 cm apart.
# Lifting from step 0 then tilts the box and most carries fail, so the lift starts at step 40, where the stances agree.
FIRST, LIFTED, PUT_DOWN = 40, 150, 278
REACH = .53                      # pelvis to box centre at the start of the lift [m]
STEP = .02


@dataclass
class Lift:
    ok: bool
    mass: float = np.nan         # estimates, never the true values
    mu: float = np.nan


class Walker:
    """NVIDIA's walking policy: velocity command -> targets for legs and waist."""

    def __init__(self):
        path = REPO / "models" / "walker"
        self.balance, self.walk = (H._one_thread_session(str(path / f"{n}.onnx")) for n in ("Balance", "Walk"))
        self.reset()

    def reset(self):
        self.history = collections.deque(maxlen=6)

    def __call__(self, d, command):
        if not self.history:
            self.action = (d.qpos[7:22] - WALK_POSE) / .25
        w, x, y, z = d.qpos[3:7]
        gravity = quat_rotate_inverse_xyzw(np.array([x, y, z, w]), np.array([0, 0, -1.]))
        q = d.qpos[7:36].copy()
        q[LEGS] -= WALK_POSE
        obs = np.concatenate([np.array(command) * [2, 2, .5], [.74, 0, 0, 0], d.qvel[3:6] * .5, gravity, q,
                              d.qvel[6:35] * .05, self.action]).astype(np.float32)
        while len(self.history) < 5:
            self.history.append(obs)
        self.history.append(obs)
        net = self.walk if np.linalg.norm(command) > .05 else self.balance
        self.action = net.run(None, {net.get_inputs()[0].name: np.concatenate(self.history)[None]})[0].ravel().astype(float)
        return self.action * .25 + WALK_POSE


class Robot:
    def __init__(self, scene=None, on_step=None):
        self.s = scene or Scene()
        self.walker = Walker()
        self.weigher = Weigher.load(REPO / "models" / "v1_weigher.pt")
        self.on_step = on_step   # called after every control step (video, GUI)
        self.arms_free = (H.STAND[15:].copy(), np.full(14, 40.), np.full(14, 1.))
        self.force = np.array([[SQUEEZE, 0, 0]] * 2)

    def start(self, boxes, pose, seed):
        self.s.load(boxes, pose, seed)
        self.rng, self.seed = np.random.default_rng([seed, 2]), seed
        self.t, self.holding = 0., False
        self.carried = 0.        # time when the last carry ended
        self._take_over(H.STAND[LEGS], WALK_KP, WALK_KD, *self.arms_free)
        self.drive((0, 0, 0), 1.)

    @property
    def fell(self):
        return self.s.fell

    def pose(self):
        """Measured pose of the robot: truth plus 1 cm and 0.6 degrees of noise."""
        return self.s.robot_pose() + self.rng.normal(0, .01, 3)

    def see_box(self, i):
        """Measured pose of a box, with the same noise."""
        return self.s.box_pose(i) + self.rng.normal(0, .01, 3)

    # --- control ---------------------------------------------------------------------------------------------------

    def _take_over(self, legs, kp, kd, arm, arm_kp, arm_kd):
        """Hand control to the walker. Legs blend over 0.4 s from the given targets; arms move to `arm`."""
        self.walker.reset()
        self.legs0 = np.array(legs, float), np.array(kp, float), np.array(kd, float)
        self.legs_blend, self.blend = 0., 0.
        self.arm0, self.arm = self.s.d.qpos[22:36].copy(), (arm, arm_kp, arm_kd)

    def step(self, command):
        """One control step (20 ms) under the walker."""
        s, d = self.s, self.s.d
        self.blend, self.legs_blend = min(1., self.blend + STEP / .4), min(1., self.legs_blend + STEP / .4)
        b, target, kp, kd = self.legs_blend, np.empty(29), np.empty(29), np.empty(29)
        target[LEGS] = (1 - b) * self.legs0[0] + b * self.walker(d, command)
        kp[LEGS], kd[LEGS] = (1 - b) * self.legs0[1] + b * WALK_KP, (1 - b) * self.legs0[2] + b * WALK_KD
        arm, kp[15:], kd[15:] = self.arm
        target[15:] = arm if self.holding else (1 - self.blend) * self.arm0 + self.blend * arm
        limits = s.policy.torque_limits
        for _ in range(H.SUBSTEPS):
            tau = (target - d.qpos[7:36]) * kp - d.qvel[6:35] * kd
            if self.holding:
                for a in (0, 1):
                    tau[H.ARMS] += s.force_to_torque(a) @ self.force[a]
            d.ctrl[:29] = np.clip(tau, -limits, limits)
            mujoco.mj_step(s.m, d)
        if d.xpos[s.pelvis][2] < .35:   # the HAIC clip bends lower, so there the harness checks at 0.3 m
            s.fell = True
        self._after()

    def _after(self):
        self.t += STEP
        if self.on_step:
            self.on_step(self)

    def dropped(self):
        return self.holding and self.s.box_height() < .35

    def drive(self, command, seconds):
        for _ in range(int(round(seconds / STEP))):
            if self.fell or self.dropped():
                return False
            self.step(command)
        return True

    def _policy(self, first, last, squeeze_until):
        """Play steps first..last-1 of the HAIC clip."""
        s = self.s
        s.k = first
        while s.k < last and not self.fell:
            s.observe()
            yield s.k
            s.advance(self.force if s.grip_window[0] <= s.k <= squeeze_until else None)
            self._after()

    # --- skills ----------------------------------------------------------------------------------------------------

    def walk_to(self, goal, corners=(), tol=.025, timeout=60.):
        """Walk through the corners, then line up with goal (x, y, yaw). Returns arrived, dropped, fell or timeout.
        tol: allowed distance error [m]. The weight estimate shifts by about 0.1 kg per centimetre before a lift."""
        end, reach = self.t + timeout, .2 if self.holding else .35
        for c in corners:
            while np.linalg.norm(np.asarray(c) - self.pose()[:2]) > reach:
                if self.fell or self.dropped() or self.t > end:
                    return self._why()
                self.step(self._head_for(c))
        far, settled = True, 0
        while settled < 40:
            if self.fell or self.dropped() or self.t > end:
                return self._why()
            p = self.pose()
            e, turn = goal[:2] - p[:2], wrap(goal[2] - p[2])
            dist = np.linalg.norm(e)
            far = far and dist > .5
            near = dist < tol and abs(turn) < .05 or settled and dist < 2 * tol and abs(turn) < .1
            settled = settled + 1 if near else 0
            if near:
                v = np.zeros(3)
            elif far:
                v = self._head_for(goal[:2])
            else:
                c, sn = np.cos(p[2]), np.sin(p[2])
                v = np.array([*np.clip([c * e[0] + sn * e[1], -sn * e[0] + c * e[1]], -.3, .3), np.clip(1.2 * turn, -.5, .5)])
                v *= max(1., .12 / max(np.linalg.norm(v), 1e-6))
            self.step(v)
        return "arrived"

    def _why(self):
        return "fell" if self.fell else "dropped" if self.dropped() else "timeout"

    def _head_for(self, xy):
        p = self.pose()
        turn = wrap(np.arctan2(xy[1] - p[1], xy[0] - p[0]) - p[2])
        forward = .5 * max(0., np.cos(turn)) ** 3 if abs(turn) < 1 else 0.
        return np.array([forward, 0, np.clip(1.5 * turn, -.6, .6)])

    def lift(self, i):
        """Lift box i and estimate its mass and friction on the way up."""
        s = self.s
        s.activate(i)
        s.policy.reset_history()
        s.policy.refmotion.t = FIRST
        self.signals = []
        for k in self._policy(FIRST, LIFTED, LIFTED):
            self.signals.append(record(s, k, s.out, self.rng))
        if self.fell:
            return Lift(False)
        ok = s.box_height() > .42
        out, q = s.out, s.d.qpos[22:36].copy()
        if ok:  # same arm torque at the switch, but a stiffer spring
            hold = (q + (out.target_dof_pos[15:] - q) / ARM_GAIN, out.dof_kps[15:] * ARM_GAIN, out.dof_kds[15:] * ARM_GAIN ** .5)
            self.holding = True
        else:
            hold = self.arms_free
        self._take_over(out.target_dof_pos[LEGS], out.dof_kps[LEGS], out.dof_kds[LEGS], *hold)
        self.drive((0, 0, 0), 1.)
        if not ok or self.fell or self.dropped():   # a box lost in the first second counts as not lifted
            self.holding = False
            return Lift(False)
        return Lift(True, *(self.weigher.read(np.array(self.signals)) if self.weigher else ()))

    def put_down(self):
        """Put the held box on the floor in front of the robot, with the last part of the HAIC clip."""
        self.carried = self.t
        s, p, d = self.s, self.s.policy, self.s.d
        p.refmotion.t = PUT_DOWN
        p.dof_pos_buf[:] = get_obs_from_mujoco(d, 29)["qj"][p.cor_obs_index]
        action = ((d.qpos[7:36] - p.default_pos) / np.where(p.action_scale > 0, p.action_scale, 1))[np.r_[0:19, 22:26]]
        p.action = np.zeros(23, np.float32)
        p.action[p.cor_hdmi_norm] = action
        p.action_buf[:] = p.action[:, None]
        self.holding, self.drop_speed, z = False, 0., s.box_height()
        for _ in self._policy(PUT_DOWN, s.steps, s.grip_window[1]):
            self.drop_speed, z = max(self.drop_speed, (z - s.box_height()) / STEP), s.box_height()
        self.release(s.out)

    def release(self, out=None):
        """Open the arms, stand, and step back from the box. out: last output of the HAIC policy, if it was active."""
        if self.holding:
            self.carried = self.t
        self.holding = False
        if not self.fell:
            if out is not None:
                self._take_over(out.target_dof_pos[LEGS], out.dof_kps[LEGS], out.dof_kds[LEGS], *self.arms_free)
            else:                       # the walker is already in charge: only the arms change
                self.arm0, self.arm, self.blend = self.s.d.qpos[22:36].copy(), self.arms_free, 0.
            self.drive((0, 0, 0), .8)
            self.drive((-.3, 0, 0), 2.)
