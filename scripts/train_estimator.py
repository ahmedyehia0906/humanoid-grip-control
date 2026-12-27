"""Train the estimator and report its errors on episodes it has not seen."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from estimator import HISTORY, Estimator, to_inputs  # noqa: E402
from signals import NOISE  # noqa: E402

TARGETS = ["mass", "mu", "squeeze_left", "squeeze_right"]
HELD_OUT_MASS, HELD_OUT_MU = (3.75, 4.25), (.55, .65)  # never used for training


def load(path, device):
    z = np.load(path)
    length = z["length"]
    episode = np.repeat(np.arange(len(length)), length)
    start = np.repeat(np.cumsum(length) - length, length)   # index of each frame's episode start
    held_out = (((z["mass"] >= HELD_OUT_MASS[0]) & (z["mass"] <= HELD_OUT_MASS[1])) |
                ((z["mu"] >= HELD_OUT_MU[0]) & (z["mu"] <= HELD_OUT_MU[1])))
    # Split by start seed, so whole episodes (and their random starts) stay in one split.
    split = np.where(z["seed"] < 800, "train", np.where(z["seed"] < 900, "val", "test"))
    split = np.where(held_out, "unseen", split)
    data = dict(frames=torch.from_numpy(z["frames"]).to(device), start=torch.from_numpy(start).to(device),
                episode=episode, split=split[episode], step=z["step"], valid=z["valid"], slipping=z["slipping"],
                slip_soon=z["slip_soon"], slip_mask=z["slip_mask"], mass=z["mass"][episode], mu=z["mu"][episode], floor_mu=z["floor_mu"][episode],
                squeeze_left=z["squeeze"][:, 0], squeeze_right=z["squeeze"][:, 1])
    return data


def batch_of(data, index, noise):
    """(len(index), HISTORY, FRAME) windows ending at each index, padded with the episode's first frame."""
    offsets = torch.arange(1 - HISTORY, 1, device=index.device)
    rows = torch.maximum(index[:, None] + offsets, data["start"][index][:, None])
    x = data["frames"][rows]
    return x + noise * torch.randn_like(x)


@torch.no_grad()
def predict(net, data, index, noise):
    values, slip = zip(*(net.predict(batch_of(data, i, noise)) for i in index.split(8192)))
    return torch.cat(values).cpu().numpy(), torch.cat(slip).cpu().numpy()


def report(net, data, split, noise, lift_start, prior):
    index = np.where((data["split"] == split) & data["valid"])[0]
    values, p = predict(net, data, torch.from_numpy(index).to(noise.device), noise)
    step = data["step"][index]
    rows = []
    for column, name in enumerate(TARGETS):
        truth = data[name][index]
        for phase, sel in [("before lift", step < lift_start), ("first 0.5 s of lift", (step >= lift_start) & (step < lift_start + 25)),
                           ("after", step >= lift_start + 25), ("all", step >= 0)]:
            rows.append(dict(split=split, quantity=f"{name} mean abs error", phase=phase,
                             estimator=np.abs(values[sel, column] - truth[sel]).mean(),
                             predict_average=np.abs(prior[column] - truth[sel]).mean()))
    # The mass error must not depend on how far the floor friction is from the hand friction.
    gap = np.abs(data["mu"] - data["floor_mu"])[index]
    for phase, sel in [("hand and floor friction within 0.1", gap < .1), ("more than 0.3 apart", gap > .3)]:
        rows.append(dict(split=split, quantity="mass mean abs error", phase=phase,
                         estimator=np.abs(values[sel, 0] - data["mass"][index][sel]).mean(),
                         predict_average=np.abs(prior[0] - data["mass"][index][sel]).mean()))
    m = data["slip_mask"][index]
    hit, truth = p[m] > .5, data["slip_soon"][index][m]
    share = truth.mean()
    for quantity, value in [("slip precision", (hit & truth).sum() / max(hit.sum(), 1)),
                            ("slip recall", (hit & truth).sum() / max(truth.sum(), 1))]:
        rows.append(dict(split=split, quantity=quantity, phase="all", estimator=value, predict_average=share))
    # Warning time: how long the probability has been above 0.5 without a break when the first slip starts.
    lead, full = [], np.zeros(len(data["step"]))
    full[index] = p
    for e in np.unique(data["episode"][index]):
        frames = np.where(data["episode"] == e)[0]
        slipping = frames[data["slipping"][frames] & data["slip_mask"][frames]]
        if len(slipping):
            k, count = slipping[0] - 1, 0
            while k >= frames[0] and full[k] > .5:
                k, count = k - 1, count + 1
            lead.append(count * .02)
    lead = np.array(lead)
    rows.append(dict(split=split, quantity="share of first slips warned", phase="all", estimator=(lead > 0).mean(), predict_average=""))
    rows.append(dict(split=split, quantity="median warning time of warned slips [s]", phase="all",
                     estimator=np.median(lead[lead > 0]) if (lead > 0).any() else 0, predict_average=""))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "episodes.npz"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load(args.data, device)
    noise = torch.from_numpy(NOISE).to(device)
    train = np.where((data["split"] == "train") & data["valid"])[0]
    val = torch.from_numpy(np.where((data["split"] == "val") & data["valid"])[0]).to(device)
    targets = torch.from_numpy(np.stack([data[name] for name in TARGETS], 1)).float().to(device)
    slip = torch.from_numpy(data["slip_soon"]).float().to(device)
    mask = torch.from_numpy(data["slip_mask"]).float().to(device)

    net = Estimator().to(device)
    sample = to_inputs(batch_of(data, torch.from_numpy(train[::20]).to(device), noise)[:, -1])
    net.in_mean.copy_(sample.mean(0))
    net.in_std.copy_(sample.std(0).clamp(min=1e-2))
    net.out_mean.copy_(targets[train].mean(0))
    net.out_std.copy_(targets[train].std(0))

    def loss_of(index):
        values, logit = net(batch_of(data, index, noise))
        error = values - (targets[index] - net.out_mean) / net.out_std
        regression = error[:, :2].pow(2).mean() + error[:, 2:].pow(2).mean()
        bce = F.binary_cross_entropy_with_logits(logit, slip[index], weight=mask[index], reduction="sum")
        return regression + bce / mask[index].sum().clamp(min=1)

    optimiser = torch.optim.Adam(net.parameters(), 3e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, args.epochs)
    best, path = 1e9, ROOT / "models" / "estimator.pt"
    path.parent.mkdir(exist_ok=True)
    train_index = torch.from_numpy(train).to(device)
    for epoch in range(args.epochs):
        net.train()
        for index in train_index[torch.randperm(len(train_index), device=device)].split(1024):
            optimiser.zero_grad()
            loss = loss_of(index)
            loss.backward()
            optimiser.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            score = float(np.mean([loss_of(i).item() for i in val.split(8192)]))
        print(f"epoch {epoch + 1} train {loss.item():.3f} val {score:.3f}", flush=True)
        if score < best:
            best = score
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, path)

    net.load_state_dict(torch.load(path, weights_only=True))
    ref_lift = int(data["step"].min()) + 15  # the grip window starts 15 steps before the reference lift
    prior = net.out_mean.cpu().numpy()
    rows = [r for split in ("test", "unseen") for r in report(net, data, split, noise, ref_lift, prior)]
    with open(ROOT / "results" / "estimator.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        average = r["predict_average"]
        print(f"{r['split']:<7} {r['quantity']:<42} {r['phase']:<20} {r['estimator']:.3f}  "
              f"{'' if average == '' else f'(average: {average:.3f})'}")
    print({s: len(np.unique(data["episode"][data["split"] == s])) for s in ("train", "val", "test", "unseen")})
