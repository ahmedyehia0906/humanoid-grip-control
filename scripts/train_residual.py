"""Train method E with PPO, one environment per CPU core."""
import argparse
import csv
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ppo import ActorCritic, advantages, update  # noqa: E402
from residual_env import ACTION, CRITIC_OBS, OBS, ResidualEnv  # noqa: E402

ROLLOUT = 1024  # steps per environment per iteration


def worker(pipe, seed):
    """Receive network weights, collect ROLLOUT steps with them, send the data back."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    env, net = ResidualEnv(seed), ActorCritic(OBS, CRITIC_OBS, ACTION)
    obs, critic_obs = env.reset()
    while True:
        weights = pipe.recv()
        if weights is None:
            return
        net.load_state_dict(weights)
        keys = ("obs", "critic_obs", "actions", "logp", "rewards", "dones")
        data, episodes = {k: [] for k in keys}, []
        with torch.no_grad():
            for _ in range(ROLLOUT):
                dist = net.distribution(torch.from_numpy(obs))
                action = dist.sample()
                out, reward, done, info = env.step(action.numpy())
                for key, value in zip(keys, (obs, critic_obs, action.numpy(), dist.log_prob(action).sum().item(),
                                             reward, float(done))):
                    data[key].append(value)
                if done:
                    episodes.append(info)
                    out = env.reset()
                obs, critic_obs = out
        data = {k: np.asarray(v, np.float32) for k, v in data.items()}
        forces = (np.clip(data["actions"], -1, 1) + 1).mean(0) / 2 * [60, 60, 30, 30]
        pipe.send((data, critic_obs, episodes, forces))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=float, default=1e6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = ActorCritic(OBS, CRITIC_OBS, ACTION).to(device)
    optimiser = torch.optim.Adam(net.parameters(), 3e-4)

    context = mp.get_context("spawn")
    pipes, processes = [], []
    for i in range(args.workers):
        ours, theirs = context.Pipe()
        processes.append(context.Process(target=worker, args=(theirs, 1000 * args.seed + i), daemon=True))
        processes[-1].start()
        pipes.append(ours)

    model = ROOT / "models" / f"residual_s{args.seed}.pt"
    curve = open(ROOT / "results" / f"residual_s{args.seed}_curve.csv", "w", newline="")
    writer = None
    start, steps, iteration = time.time(), 0, 0
    iterations = int(np.ceil(args.steps / (ROLLOUT * args.workers)))
    while iteration < iterations:
        weights = {k: v.cpu() for k, v in net.state_dict().items()}
        for pipe in pipes:
            pipe.send(weights)
        results = [pipe.recv() for pipe in pipes]

        batch, episodes, forces = [[] for _ in range(6)], [], []
        for data, last_critic_obs, eps, force in results:
            t = {k: torch.from_numpy(v).to(device) for k, v in data.items()}
            with torch.no_grad():
                values = net.value(t["critic_obs"])
                last = net.value(torch.from_numpy(last_critic_obs).to(device))
            adv = advantages(t["rewards"].cpu(), values.cpu(), t["dones"].cpu(), last.cpu()).to(device)
            for part, x in zip(batch, (t["obs"], t["critic_obs"], t["actions"], t["logp"], adv, adv + values)):
                part.append(x)
            episodes += eps
            forces.append(force)
        batch = [torch.cat(part) for part in batch]
        update(net, optimiser, batch)
        net.actor_norm.update(batch[0])  # after the update, so it uses the same scaling as the rollout
        net.critic_norm.update(batch[1])

        iteration += 1
        steps += len(batch[0])
        squeeze_l, squeeze_r, lift_l, lift_r = np.mean(forces, 0)
        row = dict(steps=steps, seconds=round(time.time() - start), episodes=len(episodes),
                   success=round(float(np.mean([e["success"] for e in episodes])), 3) if episodes else "",
                   fell=round(float(np.mean([e["fell"] for e in episodes])), 3) if episodes else "",
                   reward=round(float(batch[5].mean()), 3), squeeze=round(float(squeeze_l + squeeze_r) / 2, 1),
                   lift=round(float(lift_l + lift_r) / 2, 1), std=round(float(net.log_std.exp().mean()), 3))
        if writer is None:
            writer = csv.DictWriter(curve, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
        curve.flush()
        if iteration % 5 == 0 or iteration == iterations:
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, model)
            print(row, flush=True)

    for pipe in pipes:
        pipe.send(None)
    for p in processes:
        p.join()
