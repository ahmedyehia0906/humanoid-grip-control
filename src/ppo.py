"""A compact PPO: actor and critic networks, advantage estimation and the clipped update."""
import torch
from torch import nn


class RunningNorm(nn.Module):
    """Keeps the mean and variance of all inputs seen, and scales inputs with them."""

    def __init__(self, size):
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("var", torch.ones(size))
        self.register_buffer("count", torch.tensor(1e-4))

    def update(self, x):
        n, total = len(x), self.count + len(x)
        delta = x.mean(0) - self.mean
        self.var.copy_((self.var * self.count + x.var(0, unbiased=False) * n + delta ** 2 * self.count * n / total) / total)
        self.mean.add_(delta * n / total)
        self.count.copy_(total)

    def forward(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + 1e-4)).clamp(-5, 5)


def mlp(inputs, outputs, hidden=128):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU(),
                         nn.Linear(hidden, outputs))


class ActorCritic(nn.Module):
    """The actor sees only measurable signals. The critic may see more (used during training only)."""

    def __init__(self, obs_size, critic_size, action_size):
        super().__init__()
        self.actor_norm, self.critic_norm = RunningNorm(obs_size), RunningNorm(critic_size)
        self.actor, self.critic = mlp(obs_size, action_size), mlp(critic_size, 1)
        self.log_std = nn.Parameter(torch.full((action_size,), -1.0))
        with torch.no_grad():  # start near 30 N squeeze and almost no lift
            self.actor[-1].weight *= .01
            self.actor[-1].bias.copy_(torch.tensor([0., 0., -.8, -.8])[:action_size])

    def mean_action(self, obs):
        return self.actor(self.actor_norm(obs))

    def distribution(self, obs):
        return torch.distributions.Normal(self.mean_action(obs), self.log_std.exp())

    def value(self, critic_obs):
        return self.critic(self.critic_norm(critic_obs)).squeeze(-1)


def advantages(rewards, values, dones, last_value, gamma=.99, lam=.95):
    """Generalised advantage estimation over one rollout of one environment."""
    adv, running = torch.zeros_like(rewards), 0.0
    for t in reversed(range(len(rewards))):
        next_value = last_value if t == len(rewards) - 1 else values[t + 1]
        alive = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * alive - values[t]
        running = delta + gamma * lam * alive * running
        adv[t] = running
    return adv


def update(net, optimiser, batch, epochs=5, minibatch=512, clip=.2, entropy_weight=.003):
    obs, critic_obs, actions, old_logp, adv, returns = batch
    adv = (adv - adv.mean()) / (adv.std() + 1e-6)
    for _ in range(epochs):
        for i in torch.randperm(len(obs), device=obs.device).split(minibatch):
            dist = net.distribution(obs[i])
            ratio = torch.exp(dist.log_prob(actions[i]).sum(-1) - old_logp[i])
            policy_loss = -torch.min(ratio * adv[i], ratio.clamp(1 - clip, 1 + clip) * adv[i]).mean()
            value_loss = (net.value(critic_obs[i]) - returns[i]).pow(2).mean()
            loss = policy_loss + .5 * value_loss - entropy_weight * dist.entropy().sum(-1).mean()
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.actor.parameters(), 1.0)   # clipped separately, so the critic's
            nn.utils.clip_grad_norm_(net.critic.parameters(), 1.0)  # large gradients do not shrink the actor's
            optimiser.step()
