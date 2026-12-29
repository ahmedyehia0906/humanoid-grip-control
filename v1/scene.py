"""One G1 and several identical-looking boxes in one MuJoCo scene. One box at a time is the "active" box."""
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import harness as H  # noqa: E402

BOX_HALF = np.array([.14, .18, .175])


def yaw_of(xmat):
    r = np.asarray(xmat).reshape(3, 3)
    return float(np.arctan2(r[1, 0], r[0, 0]))


def yaw_quat(a):
    return np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Scene(H.BoxCarry):
    """BoxCarry (frozen HAIC policy, arm forces) with n boxes. The parent's methods act on the active box."""

    def __init__(self, n=3):
        super().__init__()
        spec = mujoco.MjSpec.from_file(str(H.ROOT / "assets/robots/g1" / H.TASKS["box"][2]))
        condim = int(spec.geom("left_hand_collision").condim)
        spec.geom("floor").rgba = [.93, .93, .92, 1]
        names = ["box"] + [f"box{i}" for i in range(1, n)]
        for i, name in enumerate(names[1:], 1):
            b = spec.worldbody.add_body(name=name, pos=[10 + i, 0, BOX_HALF[2]])
            b.explicitinertial, b.mass, b.inertia, b.ipos = True, 1., [.01] * 3, [0, 0, 0]
            b.add_freejoint()
            b.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=BOX_HALF, rgba=spec.geom("box").rgba)
        for name in names:
            spec.add_pair(name=f"{name}_floor", geomname1="floor", geomname2=name).condim = condim
        self.m = spec.compile()
        self.m.opt.timestep = .002
        self.d = mujoco.MjData(self.m)
        self.J = np.zeros((3, self.m.nv))
        find = lambda kind, name: mujoco.mj_name2id(self.m, kind, name)
        O = mujoco.mjtObj
        body = lambda name: find(O.mjOBJ_BODY, name)
        self.pelvis = body("pelvis")
        self.hands = [body("left_wrist_yaw_link"), body("right_wrist_yaw_link")]
        self.palms = [find(O.mjOBJ_GEOM, "left_hand_collision"), find(O.mjOBJ_GEOM, "right_hand_collision")]
        self.box_ids = [body(x) for x in names]
        self.geom_ids = [find(O.mjOBJ_GEOM, x) for x in names]
        self.pair_ids = [find(O.mjOBJ_PAIR, f"{x}_floor") for x in names]
        self.qadr = [int(self.m.jnt_qposadr[self.m.body_jntadr[b]]) for b in self.box_ids]
        self.m.geom_condim[self.geom_ids] = condim
        for x in (self.m.dof_damping, self.m.dof_armature, self.m.dof_frictionloss):   # like the original box
            dofs = [int(self.m.jnt_dofadr[self.m.body_jntadr[b]]) for b in self.box_ids]
            for a in dofs[1:]:
                x[a:a + 6] = x[dofs[0]:dofs[0] + 6]
        self.side = {}  # used by squeeze() only, which V1 does not call
        self.activate(0)

    def activate(self, i):
        self.active = i
        self.box, self.box_geom = self.box_ids[i], self.geom_ids[i]
        self.floor_pair, self.box_q = self.pair_ids[i], self.qadr[i]

    def load(self, boxes, robot, seed):
        """boxes: dicts with mass, mu, floor_mu, x, y, yaw. robot: (x, y, yaw) of the pelvis."""
        m, d, rng = self.m, self.d, np.random.default_rng([seed, 1])
        for i, geom in enumerate(self.geom_ids):
            b = boxes[i] if i < len(boxes) else dict(mass=1., mu=1., floor_mu=1.)
            m.body_mass[self.box_ids[i]] = b["mass"]
            m.body_inertia[self.box_ids[i]] = self.inertia0 * b["mass"] / self.mass0
            m.geom_priority[geom] = 1
            m.geom_friction[geom] = [b["mu"], .1 * b["mu"], .1 * b["mu"]]
            f = b["floor_mu"]
            m.pair_friction[self.pair_ids[i]] = [f, f, .1 * f, .1 * f, .1 * f]
        mujoco.mj_setConst(m, d)
        mujoco.mj_resetData(m, d)
        d.qpos[:7] = [robot[0], robot[1], .8, *yaw_quat(robot[2])]
        d.qpos[7:36] = H.STAND + rng.uniform(-.02, .02, 29)
        for i, q in enumerate(self.qadr):
            if i < len(boxes):
                b = boxes[i]
                d.qpos[q:q + 7] = [b["x"], b["y"], BOX_HALF[2], *yaw_quat(b["yaw"])]
            else:
                d.qpos[q:q + 7] = [30 + 2 * i, 30, BOX_HALF[2], 1, 0, 0, 0]
        self.fell, self.k, self.box_z = False, 0, []
        self.activate(0)
        mujoco.mj_forward(m, d)

    def robot_pose(self):
        return np.array([*self.d.xpos[self.pelvis][:2], yaw_of(self.d.xmat[self.pelvis])])

    def box_pose(self, i=None):
        b = self.box if i is None else self.box_ids[i]
        return np.array([*self.d.xpos[b][:2], yaw_of(self.d.xmat[b])])

    def box_height(self, i=None):
        return float(self.d.xpos[self.box if i is None else self.box_ids[i]][2])

    def box_upright(self, i):
        b = self.box_ids[i]
        return bool(self.d.xpos[b][2] < .22 and self.d.xmat[b].reshape(3, 3)[2, 2] > .95)
