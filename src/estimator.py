"""Small GRU that estimates box mass, hand friction, the squeeze of each hand and imminent slip from the last 0.5 s of robot signals."""
from collections import deque

import numpy as np
import torch
from torch import nn

from signals import FRAME, NOISE, frame

HISTORY = 25  # control steps


def to_inputs(x):
    """Noisy frames -> network inputs: the PD targets become tracking errors."""
    x = x.clone()
    x[..., 42:56] -= x[..., 0:14]  # target - measured position
    return x


class Estimator(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.gru = nn.GRU(FRAME, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 5)  # mass, friction, squeeze left and right (all normalised), slip logit
        for name, size in (("in_mean", FRAME), ("in_std", FRAME), ("out_mean", 4), ("out_std", 4)):
            self.register_buffer(name, torch.zeros(size) if name.endswith("mean") else torch.ones(size))

    def forward(self, noisy_frames):
        """(batch, HISTORY, FRAME) -> normalised mass, friction and squeezes (batch, 4), slip logit (batch,)."""
        x = (to_inputs(noisy_frames) - self.in_mean) / self.in_std
        y = self.head(self.gru(x)[1][-1])
        return y[:, :4], y[:, 4]

    def predict(self, noisy_frames):
        """Returns mass [kg], friction, squeeze left and right [N] in one tensor, and the slip probability."""
        y, slip = self(noisy_frames)
        return y * self.out_std + self.out_mean, torch.sigmoid(slip)


class OnlineEstimator:
    """Runs the network during an episode. Make a new one for every episode."""

    def __init__(self, path, seed):
        self.net = Estimator()
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.net.eval()
        self.rng = np.random.default_rng(seed)
        self.history = deque(maxlen=HISTORY)

    @torch.no_grad()
    def __call__(self, env, k, out):
        """Returns mass, friction, slip probability and the squeeze of both hands."""
        x = frame(env, k, out) + NOISE * self.rng.standard_normal(FRAME).astype(np.float32)
        while len(self.history) < HISTORY - 1:  # at the start, repeat the first frame
            self.history.append(x)
        self.history.append(x)
        values, slip = self.net.predict(torch.from_numpy(np.stack(self.history))[None])
        mass, mu, left, right = values[0].tolist()
        return mass, mu, float(slip[0]), np.array([left, right])


def learned_values(path, seed):
    """The estimate used by method D, kept inside the ranges the network was trained on."""
    online = OnlineEstimator(path, seed)

    def estimate(env, k, out):
        mass, mu, slip, squeeze = online(env, k, out)
        return float(np.clip(mass, .5, 6)), float(np.clip(mu, .3, 1.2)), slip, np.maximum(squeeze, 0)

    return estimate
