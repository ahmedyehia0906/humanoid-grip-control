"""A more realistic model of the arms during the carry, and several ways to hold the box with it.

What changes against V1, only from the moment the arms take over the lifted box:
- the spring-damper loop runs inside the motor driver every 1 ms, on slightly old, noisy measurements;
- the computer sends targets, gains and extra torque at 500 Hz, and they arrive some milliseconds late;
- each motor has a torque-speed limit, friction, rotor inertia, and delivers a little less torque than it is told.
Every method starts from the same lifted state, because the lift itself is unchanged."""
import collections
from dataclasses import dataclass

import mujoco
import numpy as np

from robot import LEGS, STEP, WALK_KD, WALK_KP, Robot
from scene import BOX_HALF, H, Scene

DT = .001
WRIST = np.array([0, 0, 0, 0, 0, 1, 1] * 2, bool)          # wrist pitch and yaw: small 4010 motors, the others are 5020
each = lambda big, small: np.where(WRIST, small, big)
G = 9.81


@dataclass
class Motor:
    """Times in ms. whole: the old, too pessimistic test, where the complete torque arrives late."""
    command: int = 5             # computer -> motor
    state: int = 2               # motor -> computer
    driver: int = 1              # inside the driver
    whole: int = 0
    gain: tuple = (.85, 1.)      # delivered / commanded torque, drawn per joint
    friction: float = .6         # Nm
    viscous: float = .06
    noise_q: float = .0005       # rad
    noise_v: float = .05         # rad/s
    limits: bool = True          # torque-speed limits
    real: bool = True            # False: V1's ideal motors


IDEAL = Motor(command=0, state=0, driver=0, gain=(1., 1.), noise_q=0., noise_v=0., limits=False, real=False)


@dataclass
class Hold:
    """How the arms hold the box. kp, kd: for one arm, or a multiple of HAIC's gains."""
    times: float = 0.                    # multiple of HAIC's stiffness (0: use kp, kd)
    kp: tuple = (100, 100, 40, 40, 20, 20, 20)     # NVIDIA's gains on the real G1
    kd: tuple = (5, 5, 2, 2, 2, 2, 2)
    squeeze: float = 40.                 # N per hand, on top of what the lift already presses
    feel: bool = False                   # carry arms, load and squeeze by a model that uses the felt weight and grip
    side: bool = False                   # the model also knows how far sideways the centre of mass is (true value)
    least: float = 50.                   # N per hand, smallest squeeze of the model (largest: 80)
    points: bool = False                 # two contact points per arm: the hand in front, the wrist behind
    margin: float = 1.8                  # squeeze against the smallest one that friction needs
    front: float = 20.                   # N per hand, smallest squeeze at the hand; the rest up to `least` is at the wrist
    level: bool = False                  # slowly correct mean hand height and roll, never the squeeze


SOFT = dict(kp=(60, 60, 60, 60, 40, 40, 40), kd=(3, 3, 3, 3, 1, 1, 1))
HOLDS = {"V1 stiff": Hold(times=10.), "V1 soft": Hold(times=1.), "hardware gains": Hold(),
         "one contact": Hold(**SOFT, feel=True, least=65),
         "two contacts": Hold(feel=True, points=True, least=65, front=25)}


SHELL = .5                                                  # kg, the empty box


class LoadScene(Scene):
    """One box: a 0.5 kg shell and contents that sit off centre, or slide on the inner floor (friction .1).

    shift: centre of mass of the whole box against its middle [m]. slides: the contents are free to move, 8 cm forward and
    back, 12 cm to each side. width: outer width [m]; the box of HAIC has .36. All loads use the same model."""

    def __init__(self, shift=(0, 0), slides=False, width=.36):
        self.shift, self.slides = np.asarray(shift, float), slides
        from_file = mujoco.MjSpec.from_file

        def with_contents(path):
            spec = from_file(path)
            spec.geom("box").size = [BOX_HALF[0], width / 2, BOX_HALF[2]]
            body = spec.body("box")
            for name, axis, room in (("x", [1, 0, 0], .08), ("y", [0, 1, 0], .12)):
                body = body.add_body(name=f"inside_{name}")
                body.explicitinertial, body.mass, body.inertia, body.ipos = True, .01, [1e-5] * 3, [0, 0, 0]
                body.add_joint(name=f"slide_{name}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=axis, range=[-room, room],
                               limited=True, damping=.5, armature=0, frictionloss=.01)
                e = spec.add_equality(name=f"lock_{name}", type=mujoco.mjtEq.mjEQ_JOINT, name1=f"slide_{name}")
                e.objtype, e.solref = mujoco.mjtObj.mjOBJ_JOINT, [.004, 1]
            return spec
        mujoco.MjSpec.from_file = staticmethod(with_contents)
        try:
            super().__init__(1)
        finally:
            mujoco.MjSpec.from_file = from_file

    def load(self, boxes, robot, seed):
        m = self.m
        part = boxes[0]["mass"] - SHELL - .01
        for k, name in enumerate("xy"):
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"inside_{name}")
            m.body_mass[b], m.body_inertia[b] = (part, [.02 * part] * 3) if name == "y" else (.01, [1e-5] * 3)
            a = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"slide_{name}")]
            m.dof_frictionloss[a] = .1 * part * G if self.slides else 0.
            e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"lock_{name}")
            m.eq_data[e, 0], m.eq_active0[e] = self.shift[k] * boxes[0]["mass"] / part, not self.slides
        super().load([dict(boxes[0], mass=SHELL)], robot, seed)
        self.inside = [int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"slide_{n}")]) for n in "xy"]
        if not self.slides:
            self.d.qpos[self.inside] = m.eq_data[:, 0][[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"lock_{n}") for n in "xy"]]
            mujoco.mj_forward(m, self.d)

    def press(self):
        """True contact force of the left and right arm on the box along the normals [N] (simulator only)."""
        m, d, out, w = self.m, self.d, np.zeros(2), np.zeros(6)
        for i in range(d.ncon):
            pair = m.geom_bodyid[d.contact[i].geom]
            if self.box in pair:
                name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(pair[0] if pair[1] == self.box else pair[1]))
                if name.startswith(("left", "right")):
                    mujoco.mj_contactForce(m, d, i, w)
                    out[int(name.startswith("right"))] += w[0]
        return out


class ArmRobot(Robot):
    def __init__(self, scene=None, hold=HOLDS["V1 stiff"], motor=Motor()):
        super().__init__(scene)
        self.hold, self.motor = hold, motor
        m = self.s.m
        self.model = mujoco.MjData(m)                       # scratch copy for gravity torques
        self.dofs = np.arange(6 + 15, 6 + 29)
        if not hasattr(self.s, "usual"):                    # once per scene: a later robot may find realistic values in it
            self.s.usual = {k: getattr(m, k)[self.dofs].copy() for k in ("dof_armature", "dof_frictionloss", "dof_damping")}
        self.usual = self.s.usual
        self.trace, self.switched, self.arrived = [], False, False

    def start(self, *a):
        self._motors(False)
        self.trace, self.switched, self.arrived = [], False, False
        super().start(*a)

    def _motors(self, on):
        """Swap the arm joints between V1's ideal motors and the realistic ones."""
        m, c = self.s.m, self.motor
        on = on and c.real
        m.opt.timestep = DT if on else .002
        new = dict(dof_armature=each(.00361, .00425), dof_frictionloss=np.full(14, c.friction),
                   dof_damping=np.full(14, c.viscous)) if on else self.usual
        for k, v in new.items():
            getattr(m, k)[self.dofs] = v
        m.jnt_actfrcrange[16:30, 1] = each(31.9, 8.6) if on else each(25., 5.)      # else MuJoCo clips a second time
        m.jnt_actfrcrange[16:30, 0] = -m.jnt_actfrcrange[16:30, 1]
        self.realistic = on

    def _take_over(self, legs, kp, kd, arm, arm_kp, arm_kd):
        super()._take_over(legs, kp, kd, arm, arm_kp, arm_kd)
        self._motors(self.holding)
        if self.holding:
            self.felt, self.switched = self.weigh(), True
            self._begin_hold()

    def put_down(self):
        self.arrived = self.arrived or not (self.fell or self.dropped())
        self._motors(False)                                 # HAIC's own motion, as in V1
        super().put_down()

    def release(self, out=None):
        self._motors(False)
        super().release(out)

    def weigh(self):
        from robot import Lift
        return Lift(True, *self.weigher.read(np.array(self.signals)))

    def _begin_hold(self):
        s, h, c, o = self.s, self.hold, self.motor, self.s.out
        rng = np.random.default_rng([self.seed, 5])
        self.q0 = s.d.qpos[22:36].copy()
        haic_kp, haic_kd = o.dof_kps[15:], o.dof_kds[15:]
        self.tau0 = haic_kp * (o.target_dof_pos[15:] - self.q0)      # what the springs carry at the switch
        self.kp = haic_kp * h.times if h.times else np.tile(h.kp, 2).astype(float)
        self.kd = haic_kd * h.times ** .5 if h.times else np.tile(h.kd, 2).astype(float)
        self.gain = rng.uniform(*c.gain, 14)
        self.noise = rng
        self.lift_, self.roll, self.level0, self.last, self.reach = 0., 0., None, np.zeros(14), [0., 0.]
        self.tick = 0
        self.seen = collections.deque(maxlen=64)
        self.sent = collections.deque()
        self.active = None
        self.late = collections.deque()

    def _model(self, q, quat):
        """Joint torque that carries the arms and the felt load, and presses the box, at rest."""
        s, d, m = self.s, self.model, self.s.m
        d.qpos[:] = s.d.qpos
        d.qpos[3:7], d.qpos[22:36], d.qvel[:] = quat, q, 0
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        out = np.zeros(m.nv)
        mujoco.mj_rne(m, d, 0, out)
        weight, mu = np.clip(self.felt.mass, 1., 5.) * G, np.clip(self.felt.mu, .4, 1.2)
        pos = np.array([d.xpos[h] for h in s.hands])
        across = pos[0] - pos[1]                            # from the right hand to the left one
        tilt = weight * (s.shift[1] if self.hold.side else 0.) / .36
        up = weight / 2 + np.array([1, -1]) * (tilt + self.roll / .36) + self.lift_ / 2
        press = np.clip(1.8 * up.max() / mu, self.hold.least, 80.)
        up = np.clip(up, 0, .7 * mu * press)
        flat = np.array([across[0], across[1], 0]) / (np.hypot(*across[:2]) + 1e-9)
        tau, J = out[self.dofs].copy(), np.zeros((3, m.nv))
        R = d.xmat[s.pelvis].reshape(3, 3)
        mujoco.mj_kinematics(m, d)
        spots = []                                          # per arm: (point, lift) for the hand in front and the wrist behind
        ahead = R[:, 0] * [1, 1, 0] / np.hypot(*R[:2, 0])
        for a in (0, 1):
            wrist, palm = pos[a], d.geom_xpos[s.palms[a]]
            tip = wrist + 1.5 * (palm - wrist)
            if self.level0 is None:                         # where the camera sees the box, relative to the wrist
                self.reach[a] = (s.d.xpos[s.box] + self.noise.normal(0, .01, 3) - wrist) @ ahead
            share = np.clip(self.reach[a] / ((tip - wrist) @ ahead), .3, 1.1)      # lever rule
            spots.append(((tip, up[a] * share), (wrist, up[a] * (1 - share))))
        hand = np.clip(self.hold.margin * max(x[0][1] for x in spots) / mu, self.hold.front, 45)     # the same on both sides
        back = np.clip(max(self.hold.margin * max(x[1][1] for x in spots) / mu, self.hold.least - hand), 0, 60)
        for a, sign in ((0, -1), (1, 1)):
            (tip, f1), (wrist, f2) = spots[a]
            forces = ((tip, hand, f1), (wrist, back, f2)) if self.hold.points else ((wrist, press, up[a]),)
            for point, n, f in forces:
                mujoco.mj_jac(m, d, J, None, point, s.hands[a])
                tau += J[:, self.dofs].T @ (sign * n * flat + np.array([0, 0, f]))
        body = (pos - d.xpos[s.pelvis]) @ R
        return tau, np.array([body[:, 2].mean(), np.arctan2(body[0, 2] - body[1, 2], np.hypot(*(body[0] - body[1])[:2]))])

    def _host(self):
        """The computer: extra torque from late measurements."""
        h, c = self.hold, self.motor
        q, quat = self.seen[max(0, len(self.seen) - 1 - c.state)]
        if not h.feel:
            extra = self.tau0.copy()
            for a in (0, 1):
                extra += self.s.force_to_torque(a) @ np.array([h.squeeze, 0, 0])
            return extra
        if self.tick % 10 == 0:                             # the model runs at 100 Hz
            tau, now = self._model(q, quat)
            if self.level0 is None:                         # leave the lift's own torque within one second
                self.level0 = now
                self.rest = self.tau0 + sum(self.s.force_to_torque(a) @ np.array([h.squeeze, 0, 0]) for a in (0, 1)) - tau
            if h.level and self.tick > 1000 and not (abs(self.last) > .85 * each(24.8, 4.8)).any():
                e = self.level0 - now
                self.lift_ = np.clip(self.lift_ + .01 * (4500 * e[0] - .3 * self.lift_), -8, 8)
                self.roll = np.clip(self.roll + .01 * (150 * e[1] - .3 * self.roll), -1.5, 1.5)
            self.tau_model = tau
        return self.tau_model + self.rest * max(0., 1 - self.tick / 1000)

    def _arm_torque(self):
        d, c = self.s.d, self.motor
        q, v = d.qpos[22:36], d.qvel[21:35]
        self.seen.append((q.copy(), d.qpos[3:7].copy()))
        if self.tick % 2 == 0 or not c.real:
            self.sent.append((self.tick + c.command, self._host()))
        while self.sent and self.sent[0][0] <= self.tick:
            self.active = self.sent.popleft()[1]
        if self.active is None:
            self.active = self._first
        n = c.driver
        qm, vm = self.states[-1 - n] if len(self.states) > n else (q, v)
        qm, vm = qm + c.noise_q * self.noise.standard_normal(14), vm + c.noise_v * self.noise.standard_normal(14)
        tau = self.kp * (self.q0 - qm) - self.kd * vm + self.active
        if c.whole:
            self.late.append(tau)
            tau = self.late.popleft() if len(self.late) > c.whole else self.late[0]
        tau = tau * self.gain
        if c.limits:
            x1, x2 = each(30.86, 15.3), each(40.13, 24.76)
            top = np.where(v * tau > 0, each(24.8, 4.8), each(31.9, 8.6)) * np.clip((x2 - abs(v)) / (x2 - x1), 0, 1)
        else:
            top = self.s.policy.torque_limits[15:]
        self.tick += 1
        self.full = abs(tau) >= top
        self.last = np.clip(tau, -top, top)
        return self.last

    def step(self, command):
        if not (self.holding and self.realistic):
            return super().step(command) if not self.holding else self._step(command, .002)
        self._step(command, DT)

    def _step(self, command, dt):
        """One control step (20 ms) while holding. Legs as in V1, arms through the motor model."""
        s, d = self.s, self.s.d
        self.legs_blend = min(1., self.legs_blend + STEP / .4)
        b = self.legs_blend
        target = (1 - b) * self.legs0[0] + b * self.walker(d, command)
        kp, kd = (1 - b) * self.legs0[1] + b * WALK_KP, (1 - b) * self.legs0[2] + b * WALK_KD
        if self.tick == 0:
            self.states = collections.deque(maxlen=32)
            self.seen.append((d.qpos[22:36].copy(), d.qpos[3:7].copy()))
            self._first = self._host()
        limit = s.policy.torque_limits[LEGS]
        s.press_now = s.press() if hasattr(s, 'press') else np.zeros(2)
        for _ in range(int(round(STEP / dt))):
            self.states.append((d.qpos[22:36].copy(), d.qvel[21:35].copy()))
            arm = self._arm_torque()
            d.ctrl[:15] = np.clip((target - d.qpos[7:22]) * kp - d.qvel[6:21] * kd, -limit, limit)
            d.ctrl[15:29] = arm
            mujoco.mj_step(s.m, d)
            R = d.xmat[s.pelvis].reshape(3, 3)
            self.trace.append((*(R.T @ (d.xpos[s.box] - d.xpos[s.pelvis])), d.xmat[s.box].reshape(3, 3)[2, 2],
                               self.full.any(), *s.press_now, *d.qvel[21:35], *arm))
        if d.xpos[s.pelvis][2] < .35:
            s.fell = True
        self._after()
