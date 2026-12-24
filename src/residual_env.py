"""Method E: a small network chooses squeeze and lift for both hands on top of the frozen policy."""
import numpy as np
import torch

from harness import BoxCarry
from ppo import ActorCritic
from signals import FRAME, NOISE, frame

LAGS = [0, 4, 8, 12, 16]                 # control steps back that the actor sees
ACTION = 4                               # squeeze left, right, lift left, right
OBS = FRAME * len(LAGS) + ACTION
PRIVILEGED = 12                          # mass, friction, box position, velocity, tilt and height error
CRITIC_OBS = OBS + PRIVILEGED
MASS_RANGE, MU_RANGE = (.5, 6), (.3, 1.2)
HELD_OUT_MASS, HELD_OUT_MU = (3.75, 4.25), (.55, .65)  # the same ranges the estimator never saw


def to_forces(action):
    """Network action in [-1, 1] -> (2, 3) forces: squeeze 0-60 N and lift 0-30 N per hand."""
    a = (np.clip(action, -1, 1) + 1) / 2
    return np.array([[60 * a[0], 0, 30 * a[2]], [60 * a[1], 0, 30 * a[3]]])


class Observer:
    """The actor's input: noisy measurable signals with a short history, and its previous action."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.history, self.action = [], np.zeros(ACTION, np.float32)

    def __call__(self, env, k, out):
        x = frame(env, k, out) + NOISE * self.rng.standard_normal(FRAME).astype(np.float32)
        x[42:56] -= x[0:14]  # PD targets -> tracking errors
        self.history = (self.history or [x] * max(LAGS)) + [x]
        self.history = self.history[-max(LAGS) - 1:]
        return np.concatenate([self.history[-1 - lag] for lag in LAGS] + [self.action])


class ResidualGrip:
    """A trained actor as grip for BoxCarry.run; make a new one for every episode."""

    def __init__(self, path, seed):
        self.net = ActorCritic(OBS, CRITIC_OBS, ACTION)
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.observer = Observer(seed)

    @torch.no_grad()
    def __call__(self, env, k, out):
        obs = torch.from_numpy(self.observer(env, k, out))
        action = self.net.mean_action(obs).numpy().clip(-1, 1)
        self.observer.action = action.astype(np.float32)
        return to_forces(action)


class ResidualEnv:
    """Training environment. One step is one 50 Hz control step inside the grip window."""

    def __init__(self, seed):
        self.env, self.rng = BoxCarry(), np.random.default_rng(seed)
        ref = self.env.policy.refmotion
        self.ref_z = ref.body_pos_w[:, ref.body_names.index("mybox"), 2]

    def reset(self):
        while True:
            self.mass, self.mu = self.rng.uniform(*MASS_RANGE), self.rng.uniform(*MU_RANGE)
            if not (HELD_OUT_MASS[0] <= self.mass <= HELD_OUT_MASS[1] or HELD_OUT_MU[0] <= self.mu <= HELD_OUT_MU[1]):
                break
        seed = int(self.rng.integers(1, 900))  # 901+ are kept for development checks, 10001+ for the test
        env = self.env
        env.start(self.mass, self.mu, seed)
        self.observer = Observer(int(self.rng.integers(1 << 31)))
        while env.k < env.grip_window[0]:
            env.observe()
            env.advance()
        return self._observe()

    def _observe(self):
        env, d = self.env, self.env.d
        obs = self.observer(env, env.k, env.observe())
        box = d.xpos[env.box]
        privileged = np.concatenate([
            [self.mass, self.mu], box - d.xpos[env.pelvis], d.qvel[env.m.body_dofadr[env.box]:][:3],
            d.xmat[env.box][6:9], [box[2] - self.ref_z[env.k]]])
        return obs, np.concatenate([obs, privileged]).astype(np.float32)

    def step(self, action):
        """Returns (obs, critic_obs), reward, done, info."""
        env, d = self.env, self.env.d
        action = np.clip(action, -1, 1).astype(np.float32)
        change = np.mean((action - self.observer.action) ** 2)
        self.observer.action = action
        f = to_forces(action)
        env.advance(f)

        height_error = d.xpos[env.box][2] - self.ref_z[env.k]
        upright = d.xmat[env.pelvis].reshape(3, 3)[2, 2]
        force = (f[:, 0].mean() / 60 + f[:, 2].mean() / 30) / 2
        reward = np.exp(-(height_error / .15) ** 2) + .5 * max(upright, 0) - .2 * force - .1 * change

        done = env.fell or env.k > env.grip_window[1]
        info = None
        if done:
            while env.k < env.steps and not env.fell:  # finish the motion without added forces
                env.observe()
                env.advance()
            result = env.result()
            reward += 20 * result["success"] - 20 * result["fell"]
            info = dict(success=result["success"], fell=result["fell"])
        return (None if done else self._observe()), .1 * reward, done, info
