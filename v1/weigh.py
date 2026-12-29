"""Weigh a box by lifting it: weight and hand friction from the robot's own signals during the lift.

The estimator of the main project was trained on lifts that start from one fixed stance. After walking, the feet stand
closer together, and it reads 0.8 kg too high. This network is trained on lifts that follow a walk.

    python v1/weigh.py collect data/v1/lifts.npz --lifts 3000
    python v1/weigh.py train data/v1/lifts.npz                  -> models/v1_weigher.pt"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scene import REPO  # also makes src/ importable
from signals import FRAME, NOISE, frame

USED = range(70, 150, 2)     # control steps of the clip that the network sees: grasp and lift, at 25 Hz


def record(scene, k, out, rng):
    """One noisy frame of measurable signals: arm positions, speeds, torques and targets, gravity, gyro, clip phase."""
    x = frame(scene, k, out) + NOISE * rng.standard_normal(FRAME)
    x[42:56] -= x[:14]           # targets become tracking errors
    return x.astype(np.float32)


class Weigher(nn.Module):
    def __init__(self, hidden=96):
        super().__init__()
        self.gru = nn.GRU(FRAME, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, 2))
        for name, size in (("in_mean", FRAME), ("in_std", FRAME), ("out_mean", 2), ("out_std", 2)):
            self.register_buffer(name, torch.zeros(size) if name.endswith("mean") else torch.ones(size))

    def forward(self, x):
        """(batch, len(USED), FRAME) -> mass [kg] and friction, (batch, 2)"""
        h = self.gru((x - self.in_mean) / self.in_std)[1][-1]
        return self.head(h) * self.out_std + self.out_mean

    @torch.no_grad()
    def read(self, signals):
        """signals of one lift, (150, FRAME) -> mass [kg], friction"""
        return tuple(map(float, self(torch.from_numpy(signals[list(USED)])[None])[0]))

    @classmethod
    def load(cls, path):
        if not Path(path).exists():
            return None
        net = cls()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return net.eval()


_task = None


def one_lift(seed):
    """Walk to a random box from a random place, lift it, put it down. Returns signals, mass, friction, lifted."""
    global _task
    from task import Task, in_front, random_box
    torch.set_num_threads(1)
    _task = _task or Task()
    rng = np.random.default_rng([seed, 0])
    box = random_box(rng, 0.)
    box.update(mass=float(rng.uniform(1., 5.)), mu=float(rng.uniform(.4, 1.2)))
    start = in_front((box["x"], box["y"]), box["yaw"], -rng.uniform(1.1, 2.), rng.uniform(-.6, .6))
    _task.start(dict(seed=seed, boxes=[box], slots={}), (*start, box["yaw"] + rng.uniform(-.8, .8)))
    status, _ = _task.fetch(0)
    x = np.array(getattr(_task.robot, "signals", []), np.float32)
    ok = status == "lifted" and len(x) == 150
    return (x[list(USED)] if ok else np.zeros((len(USED), FRAME), np.float32)), box["mass"], box["mu"], ok


def collect(path, lifts, first_seed, workers):
    out = []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap(one_lift, range(first_seed, first_seed + lifts), chunksize=4), 1):
            out.append(r)
            if i % 100 == 0:
                print(i, "of", lifts, "lifted", sum(r[3] for r in out), flush=True)
    x, mass, mu, ok = map(np.array, zip(*out))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x=x[ok], y=np.stack([mass, mu], 1)[ok].astype(np.float32), all_mass=mass, all_mu=mu, ok=ok)


def train(path, out, epochs=150, seed=0):
    torch.manual_seed(seed)
    z = np.load(path)
    x, y = torch.from_numpy(z["x"]), torch.from_numpy(z["y"])
    n = len(x) * 85 // 100                      # the last 15 % of the seeds only measure the error
    net = Weigher()
    net.in_mean[:], net.in_std[:] = x[:n].mean((0, 1)), x[:n].std((0, 1)) + 1e-3
    net.out_mean[:], net.out_std[:] = y[:n].mean(0), y[:n].std(0)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * (n // 64 + 1))
    noise = torch.from_numpy(NOISE.astype(np.float32))
    for epoch in range(epochs):
        net.train()
        for i in torch.randperm(n).split(64):
            xb = x[i] + noise * torch.randn_like(x[i]) * .5
            loss = nn.functional.smooth_l1_loss((net(xb) - net.out_mean) / net.out_std, (y[i] - net.out_mean) / net.out_std, beta=.3)
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan.step()
        if (epoch + 1) % 30 == 0:
            net.eval()
            with torch.no_grad():
                e = (net(x[n:]) - y[n:]).abs()
            print(f"epoch {epoch + 1}: held-out mean error {e[:, 0].mean():.3f} kg, friction {e[:, 1].mean():.3f}", flush=True)
    guess = (y[n:] - y[:n].mean(0)).abs().mean(0)
    print(f"{n} lifts for training, {len(x) - n} held out; guessing the average gives {guess[0]:.2f} kg, {guess[1]:.3f}")
    torch.save(net.state_dict(), out)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=("collect", "train"))
    a.add_argument("path", type=Path)
    a.add_argument("--lifts", type=int, default=3000)
    a.add_argument("--first-seed", type=int, default=500_000)
    a.add_argument("--workers", type=int, default=8)
    a = a.parse_args()
    if a.what == "collect":
        collect(a.path, a.lifts, a.first_seed, a.workers)
    else:
        train(a.path, REPO / "models" / "v1_weigher.pt")
