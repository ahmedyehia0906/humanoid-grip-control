"""Frozen HAIC policies (box carry; box on a cart) in MuJoCo, with optional added hand forces."""
import sys
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1] / "third_party" / "HOIC-baseline"
sys.path.insert(0, str(ROOT))
import utils.intermimic as im  # noqa: E402
from utils.sim import get_obs_from_mujoco  # noqa: E402

_Session = ort.InferenceSession


def _one_thread_session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return _Session(path, opts, providers=["CPUExecutionProvider"])


im.onnxruntime.InferenceSession = _one_thread_session

STAND = np.array([-.2, .15, 0, .4, -.2, 0, -.2, -.15, 0, .4, -.2, 0, 0, 0, 0,
                  0, .2, 0, 1, 0, 0, 0, 0, -.2, 0, 1, 0, 0, 0])
ARMS = np.arange(15, 29)  # both arms, 7 joints each
FLOOR_MU = (.4, 1.2)      # range of the friction between box and floor
SUBSTEPS = 10             # 500 Hz physics and PD, 50 Hz policy and grip controller

# task -> (policy, reference motion, robot model)
TASKS = {"box": ("box_plane/policy-hbrlhotq-final.onnx", "box_1", "g1_29dof_rev_1_0_box.xml"),
         "cart": ("pull_cart_box/policy-o338vk90-final.onnx", "pull_cart_box", "g1_29dof_rev_1_0_pull_cart_box.xml")}


class BoxCarry:
    def __init__(self, force_point="wrist", task="box"):
        """task: "box" (pick up, carry, put down) or "cart" (put the box on a cart, then pull the cart).
        force_point: where J^T f acts, the wrist link origin ("wrist") or the hand centre ("palm")."""
        self.task = task
        policy, motion, xml = TASKS[task]
        self.policy = im.InterMimicRod(ROOT / "controller/policy/haic" / policy, ROOT / "controller/motion/mirobotA" / motion)
        # An explicit contact pair gives the box and the floor their own friction, apart from box and hands.
        spec = mujoco.MjSpec.from_file(str(ROOT / "assets/robots/g1" / xml))
        pair = spec.add_pair(name="box_floor", geomname1="floor", geomname2="box")
        pair.condim = int(spec.geom("left_hand_collision").condim)
        self.m = spec.compile()
        self.m.opt.timestep = 0.002
        self.d = mujoco.MjData(self.m)
        body = lambda n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, n)
        geom = lambda n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, n)
        self.box, self.pelvis = body("box"), body("pelvis")
        self.hands = [body("left_wrist_yaw_link"), body("right_wrist_yaw_link")]
        self.box_geom, hand_geom = geom("box"), geom("left_hand_collision")
        self.palms = [hand_geom, geom("right_hand_collision")]
        self.force_point = force_point
        self.m.geom_condim[self.box_geom] = self.m.geom_condim[hand_geom]
        self.floor_pair = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_PAIR, "box_floor")
        self.mass0 = self.m.body_mass[self.box]
        self.inertia0 = self.m.body_inertia[self.box].copy()
        self.box_q = self.m.jnt_qposadr[self.m.body_jntadr[self.box]]
        ref = self.policy.refmotion
        self.steps = ref.motion_steps - 1
        z = ref.body_pos_w[:, ref.body_names.index("mybox"), 2]  # reference box height
        up = np.where(z > z[0] + .02)[0]
        # The grip window is known from the motion, no contact sensor. On the cart the box stays above its start
        # height, so there the window ends at put-down: back within 2 cm of the final height after the top.
        self.put_down = int(z.argmax() + np.where(np.abs(z[z.argmax():] - z[-1]) < .02)[0][0])
        self.grip_window = (up[0] - 15, up[-1] + 3 if task == "box" else self.put_down)
        self.J = np.zeros((3, self.m.nv))
        name = lambda b: mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, b)
        self.side = {}   # robot body id -> 0 (left arm), 1 (right arm) or 2 (rest of the robot)
        for b in range(1, self.m.nbody):
            if self.m.body_rootid[b] != self.pelvis:
                continue
            a, side = b, 2
            while a > 0:
                if name(a).endswith("shoulder_pitch_link"):
                    side = 0 if name(a).startswith("left") else 1
                a = self.m.body_parentid[a]
            self.side[b] = side

    def reset(self, mass, mu, seed, floor_mu=None):
        """mu: friction between box and robot. floor_mu: box and floor, by default drawn from the seed alone,
        so every method gets the same value on the same start."""
        if floor_mu is None:
            floor_mu = np.random.default_rng([seed, 1]).uniform(*FLOOR_MU)
        self.floor_mu = float(floor_mu)
        m, d, rng = self.m, self.d, np.random.default_rng(seed)
        m.body_mass[self.box] = mass
        m.body_inertia[self.box] = self.inertia0 * mass / self.mass0
        m.geom_priority[self.box_geom] = 1  # the box friction decides every box contact but the floor's
        m.geom_friction[self.box_geom] = [mu, .1 * mu, .1 * mu]
        m.pair_friction[self.floor_pair] = [floor_mu, floor_mu, .1 * floor_mu, .1 * floor_mu, .1 * floor_mu]
        mujoco.mj_setConst(m, d)
        mujoco.mj_resetData(m, d)
        d.qpos[:7] = [0, 0, .8, 1, 0, 0, 0]
        d.qpos[7:36] = STAND + rng.uniform(-.02, .02, 29)
        d.qpos[self.box_q:self.box_q + 2] += rng.uniform(-.02, .02, 2)
        self.policy.reset_history()
        self.policy.refmotion.t = 0  # reset_history() does not reset the reference clock
        mujoco.mj_forward(m, d)

    def hand_axes(self, a):
        """Columns: inward (towards the other hand), forward, up."""
        n = self.d.xpos[self.hands[1 - a]] - self.d.xpos[self.hands[a]]
        n[2] = 0
        n /= np.linalg.norm(n) + 1e-9
        up = np.array([0., 0., 1.])
        forward = np.cross(up, n) * (1 if a == 0 else -1)  # "inward" is mirrored between the hands
        return np.stack([n, forward, up], 1)

    def force_to_torque(self, a):
        """(14, 3) matrix that turns a force in hand_axes(a) into arm joint torques: J^T R."""
        if self.force_point == "palm":
            mujoco.mj_jac(self.m, self.d, self.J, None, self.d.geom_xpos[self.palms[a]], self.hands[a])
        else:
            mujoco.mj_jacBody(self.m, self.d, self.J, None, self.hands[a])
        return self.J[:, 6 + ARMS].T @ self.hand_axes(a)

    def squeeze(self):
        """True contact force [N] between the box and each arm along the contact normals (simulator only).

        The whole arm counts: the added force acts at the wrist and reaches the box mostly through the wrist links."""
        total, wrench = np.zeros(3), np.zeros(6)
        for i in range(self.d.ncon):
            bodies = self.m.geom_bodyid[self.d.contact[i].geom]
            if self.box in bodies:
                other = bodies[0] if bodies[1] == self.box else bodies[1]
                if other in self.side:
                    mujoco.mj_contactForce(self.m, self.d, i, wrench)
                    total[self.side[other]] += wrench[0]
        return total[:2]

    def start(self, mass=1., mu=1., seed=1, floor_mu=None):
        """Begin an episode. Then call observe() and advance() once per control step."""
        self.reset(mass, mu, seed, floor_mu)
        self.k, self.fell, self.box_z = 0, False, []
        self.x0 = self.d.xpos[self.box][0]

    def observe(self):
        """Run the frozen policy for this control step."""
        self.out = self.policy.step(get_obs_from_mujoco(self.d, 29))
        return self.out

    def advance(self, f=None, on_step=None):
        """Simulate one control step with added forces f, (2, 3) in hand_axes, or None."""
        d, out, limits = self.d, self.out, self.policy.torque_limits
        for _ in range(SUBSTEPS):
            tau = (out.target_dof_pos - d.qpos[7:36]) * out.dof_kps - d.qvel[6:35] * out.dof_kds
            if f is not None:
                for a in (0, 1):
                    tau[ARMS] += self.force_to_torque(a) @ f[a]
            d.ctrl[:29] = np.clip(tau, -limits, limits)
            mujoco.mj_step(self.m, d)
        self.box_z.append(d.xpos[self.box][2])
        if on_step:
            on_step(self, self.k)
        self.k += 1
        # Tilt alone is not a fall: the robot bends past 60 degrees to put a heavy box down and stands up again.
        if d.xpos[self.pelvis][2] < .3:
            self.fell = True

    def result(self):
        d, box_z = self.d, self.box_z
        standing = d.xpos[self.pelvis][2] > .6 and d.xmat[self.pelvis].reshape(3, 3)[2, 2] > .9
        fell = self.fell or not standing
        if self.task == "cart":  # placed: the box lies on the cart 0.8 s after put-down
            at = self.put_down + 40
            placed = len(box_z) > at and .28 < box_z[at] < .45
            return dict(success=bool(placed and not fell), fell=bool(fell), placed=bool(placed), steps=len(box_z))
        carried = len(box_z) > 270 and min(box_z[150:270]) > .35
        moved = d.xpos[self.box][0] - self.x0 > 1.
        return dict(success=bool(not fell and carried and moved), fell=bool(fell), steps=len(box_z))

    def run(self, mass=1., mu=1., seed=1, grip=None, on_step=None, floor_mu=None):
        """grip(env, k, out) -> (2, 3) forces [N] on the box per hand, in hand_axes; called at 50 Hz."""
        self.start(mass, mu, seed, floor_mu)
        while self.k < self.steps and not self.fell:
            out = self.observe()
            active = self.grip_window[0] <= self.k <= self.grip_window[1]
            f = np.asarray(grip(self, self.k, out)) if grip is not None and active else None
            self.advance(f, on_step)
        return self.result()


def constant_squeeze(newtons):
    f = np.array([[newtons, 0, 0], [newtons, 0, 0]], float)
    return lambda env, k, out: f
