"""
ppo_std.py
----------
PPO with standard settings: separate actor and critic networks (64 x 64, tanh, orthogonal initialisation), clipped
objective, generalised advantage estimation, advantage normalisation per minibatch and a global gradient-norm clip.
One shared actor-critic is used by all cells.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

DEFAULTS = {"learning_rate": 3e-4, "gamma": 0.99, "gae_lambda": 0.95, "clip_ratio": 0.2, "value_loss_coef": 0.5,
            "entropy_coef": 0.0, "max_grad_norm": 0.5, "rollout_steps": 2000, "minibatch_size": 64, "epochs": 10,
            "hidden_layers": (64, 64), "activation": "tanh", "ortho_init": True, "advantage_norm": "per minibatch",
            "separate_actor_critic": True}


def default_hyperparams():
    return dict(DEFAULTS)


def _mlp(in_dim, hidden, out_dim, out_gain):
    layers, last = [], in_dim
    for h in hidden:
        lin = nn.Linear(last, h)
        nn.init.orthogonal_(lin.weight, gain=math.sqrt(2))
        nn.init.zeros_(lin.bias)
        layers += [lin, nn.Tanh()]
        last = h
    head = nn.Linear(last, out_dim)
    nn.init.orthogonal_(head.weight, gain=out_gain)
    nn.init.zeros_(head.bias)
    return nn.Sequential(*layers, head)


class ActorCriticStd(nn.Module):
    """Two separate networks (no shared trunk)."""

    def __init__(self, obs_dim, n_actions, hidden_layers=(64, 64)):
        super().__init__()
        self.actor = _mlp(obs_dim, hidden_layers, n_actions, 0.01)
        self.critic = _mlp(obs_dim, hidden_layers, 1, 1.0)

    def forward(self, x):
        return self.actor(x), self.critic(x).squeeze(-1)


class PPOStdAgent:
    def __init__(self, obs_dim, n_actions, hp):
        self.hp = hp
        self.net = ActorCriticStd(obs_dim, n_actions, tuple(hp["hidden_layers"]))
        self.optimizer = optim.Adam(self.net.parameters(), lr=hp["learning_rate"], eps=1e-5)
        self.last_bootstraps = []   # (rollout index, V(s') used, s') at each truncated episode end
        self.last_grad_norms = []   # (norm before clipping, norm after clipping) of the last update

    def act(self, state):
        s = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits, v = self.net(s)
            dist = Categorical(logits=logits)
            a = dist.sample()
        return int(a.item()), float(dist.log_prob(a).item()), float(v.item())

    def value(self, state):
        with torch.no_grad():
            return float(self.net(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0))[1].item())

    def gae(self, rewards, values, ends, terminals, boots, last_value):
        """ends[t] = 1 if an episode ended at step t; terminals[t] = 1 only for a real end (never on ns-3);
        boots[t] = V(s_{t+1}) of the true next state at a truncated end."""
        g, lam = self.hp["gamma"], self.hp["gae_lambda"]
        T = len(rewards)
        adv = np.zeros(T, dtype=np.float32)
        last = 0.0
        for t in reversed(range(T)):
            if ends[t]:
                next_v = 0.0 if terminals[t] else boots[t]
                carry = 0.0                       # no advantage flows across an episode boundary
            else:
                next_v = values[t + 1] if t + 1 < T else last_value
                carry = last
            delta = rewards[t] + g * next_v - values[t]
            last = delta + g * lam * carry
            adv[t] = last
        return adv, adv + np.asarray(values, dtype=np.float32)

    def update(self, states, actions, logps, adv, returns):
        hp = self.hp
        S = torch.as_tensor(np.array(states), dtype=torch.float32)
        A = torch.as_tensor(actions, dtype=torch.long)
        LP = torch.as_tensor(logps, dtype=torch.float32)
        ADV = torch.as_tensor(adv, dtype=torch.float32)
        RET = torch.as_tensor(returns, dtype=torch.float32)
        with torch.no_grad():
            ent0 = float(Categorical(logits=self.net(S)[0]).entropy().mean())
        sums = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "grad_norm_before_clip": 0.0}
        n_mb, n = 0, len(S)
        self.last_grad_norms = []
        for _ in range(hp["epochs"]):
            idx = np.random.permutation(n)
            for start in range(0, n, hp["minibatch_size"]):
                mb = idx[start:start + hp["minibatch_size"]]
                logits, v = self.net(S[mb])
                dist = Categorical(logits=logits)
                lp = dist.log_prob(A[mb])
                ent = dist.entropy().mean()
                a = ADV[mb]
                a = (a - a.mean()) / (a.std() + 1e-8) if len(mb) > 1 else a   # per-minibatch normalisation
                ratio = torch.exp(lp - LP[mb])
                pl = -torch.min(ratio * a, torch.clamp(ratio, 1 - hp["clip_ratio"], 1 + hp["clip_ratio"]) * a).mean()
                vl = nn.functional.mse_loss(v, RET[mb])
                loss = pl + hp["value_loss_coef"] * vl - hp["entropy_coef"] * ent
                self.optimizer.zero_grad()
                loss.backward()
                before = float(nn.utils.clip_grad_norm_(self.net.parameters(), hp["max_grad_norm"]))
                after = float(torch.norm(torch.stack([p.grad.norm() for p in self.net.parameters() if p.grad is not None])))
                self.last_grad_norms.append((before, after))
                self.optimizer.step()
                sums["policy_loss"] += pl.item()
                sums["value_loss"] += vl.item()
                sums["entropy"] += ent.item()
                sums["grad_norm_before_clip"] += before
                n_mb += 1
        return {"entropy_before_update": ent0, **{k: v / n_mb for k, v in sums.items()},
                "max_grad_norm_after_clip": max(a for _, a in self.last_grad_norms), "minibatch_steps": n_mb}
