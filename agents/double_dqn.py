"""
double_dqn.py
-------------
Double DQN agent: a Q-network, its target network and a replay buffer. The online network selects the next action
and the target network evaluates it. One shared network is used by all cells (parameter sharing).
"""

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

class QNetwork(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden_layers=(64, 64)):
        super().__init__()
        layers = []
        in_dim = obs_dim
        for h in hidden_layers:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            in_dim = h
        layers.append(nn.Linear(in_dim, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity=8000):
        self.buf = deque(maxlen=capacity)

    def push(self, *transition):
        self.buf.append(transition)

    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, d = map(np.array, zip(*batch))
        return s, a, r, s2, d

    def __len__(self):
        return len(self.buf)


class DoubleDQNAgent:
    def __init__(self, obs_dim, n_actions, lr=5e-4, gamma=0.9,
                 buffer_size=8000, batch_size=64, target_update_freq=100,
                 eps_start=1.0, eps_end=0.01, eps_decay_steps=120000,
                 hidden_layers=(64, 64)):
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = eps_decay_steps

        self.q_net = QNetwork(obs_dim, n_actions, hidden_layers)
        self.target_net = QNetwork(obs_dim, n_actions, hidden_layers)
        self.target_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)
        self.steps = 0
        self.terminal_transitions_stored = 0   # stays 0: the 200-step time limit is not a terminal state

    def epsilon(self):
        frac = min(self.steps / self.eps_decay_steps, 1.0)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def act(self, state, greedy=False):
        eps = 0.0 if greedy else self.epsilon()
        if np.random.rand() < eps:
            return np.random.randint(self.n_actions)
        with torch.no_grad():
            s = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            q_values = self.q_net(s)
            return int(torch.argmax(q_values, dim=1).item())

    def store(self, s, a, r, s2, done):
        self.buffer.push(s, a, r, s2, float(done))

    def update(self):
        if len(self.buffer) < self.batch_size:
            return None

        s, a, r, s2, d = self.buffer.sample(self.batch_size)
        s = torch.as_tensor(s, dtype=torch.float32)
        a = torch.as_tensor(a, dtype=torch.long).unsqueeze(1)
        r = torch.as_tensor(r, dtype=torch.float32).unsqueeze(1)
        s2 = torch.as_tensor(s2, dtype=torch.float32)
        d = torch.as_tensor(d, dtype=torch.float32).unsqueeze(1)

        q_values = self.q_net(s).gather(1, a)
        with torch.no_grad():
            # Double DQN: action selected by online net, evaluated by target net
            best_action = self.q_net(s2).argmax(dim=1, keepdim=True)
            next_q = self.target_net(s2).gather(1, best_action)
            target = r + self.gamma * (1 - d) * next_q

        loss = nn.functional.mse_loss(q_values, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.steps += 1
        if self.steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        return loss.item()
