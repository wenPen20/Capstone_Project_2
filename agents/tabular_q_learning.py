"""
tabular_q_learning.py
---------------------
Tabular Q-learning agent: a Q-table over binned states, epsilon-greedy exploration with a linear decay over episodes.
One shared table is used by all cells.
"""

from collections import defaultdict

import numpy as np

class TabularQAgent:
    def __init__(self, n_actions, alpha=0.1, gamma=0.9,
                 eps_start=1.0, eps_end=0.01, eps_decay_episodes=600):
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_episodes = eps_decay_episodes
        self.Q = defaultdict(lambda: np.zeros(n_actions))

    def epsilon(self, episode):
        frac = min(episode / self.eps_decay_episodes, 1.0)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def act(self, state, episode, greedy=False):
        eps = 0.0 if greedy else self.epsilon(episode)
        if np.random.rand() < eps:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.Q[state]))

    def update(self, state, action, reward, next_state, done):
        # `done` means a real terminal state; the 200-step time limit is not one
        best_next = 0.0 if done else np.max(self.Q[next_state])
        self.last_update = {"state": state, "next_state": next_state, "terminal": bool(done),
                            "best_next": float(best_next)}
        td_target = reward + self.gamma * best_next
        td_error = td_target - self.Q[state][action]
        self.Q[state][action] += self.alpha * td_error
