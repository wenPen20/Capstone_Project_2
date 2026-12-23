"""
utils.py
--------
Small helpers shared by the training, baseline and statistics scripts: timestamps, file hashes, the port check,
the run progress output, plateau statistics, the default hyperparameters of Double DQN and Tabular Q-learning, and
the paired statistical test (Wilcoxon signed-rank with a bootstrap confidence interval).
"""

import csv
import hashlib
import math
import os
import socket
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SIM_PORT = 5555                       # default ZMQ port between Python and the simulator
TORCH_THREADS_MIN, TORCH_THREADS_MAX, TORCH_THREADS_DEFAULT = 2, 4, 2
PLATEAU_WINDOW = 50                   # how many final episodes define "the plateau"

# Double DQN and Tabular Q-learning hyperparameters (PPO's are in agents/ppo_std.py)
DEFAULT_HYPERPARAMS = {
    "double_dqn": {"gamma": 0.99, "epsilon_start": 1.0, "epsilon_end": 0.01, "epsilon_decay_episodes": 600,
                   "learning_rate": 0.0003, "replay_buffer_size": 8000, "target_update_freq": 100,
                   "hidden_layers": (64, 64)},
    "tabular": {"alpha": 0.05, "gamma": 0.99, "epsilon_start": 1.0, "epsilon_end": 0.01, "epsilon_decay_episodes": 600},
}

# paired comparisons
BOOTSTRAP_SEED = 20261018
BOOTSTRAP_RESAMPLES = 10_000
MIN_DIFF = 2.0                        # team-reward points per episode: smaller differences count as a tie


def now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info() -> Dict[str, Any]:
    """The commit of this repository, if it is a git repository (recorded in run_meta.json)."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                capture_output=True, text=True).stdout
    except OSError:
        return {}
    return {"git_commit": commit or None, "git_dirty": bool(status.strip())} if commit else {}


def append_csv_row(path: str, row: Dict[str, Any]):
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def check_one_run_at_a_time(port: int = SIM_PORT):
    """Stop with a clear message when another run still holds the simulator port."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)   # only a socket that is listening blocks the bind
    try:
        s.bind(("0.0.0.0", port))
    except OSError:
        raise SystemExit(f"Port {port} is busy: another run is probably still active. Wait for it to finish, stop it, "
                         "or use another --port.")
    finally:
        s.close()


def check_torch_threads(n):
    n = int(n)
    if not TORCH_THREADS_MIN <= n <= TORCH_THREADS_MAX:
        raise SystemExit(f"PyTorch threads must be {TORCH_THREADS_MIN}..{TORCH_THREADS_MAX} (got {n}); "
                         f"{TORCH_THREADS_DEFAULT} is recommended")
    return n


def compute_plateau_stats(reward_history: List[float], window: int = PLATEAU_WINDOW):
    if len(reward_history) < window:
        window = len(reward_history)
    if window == 0:
        return 0.0, 0.0
    tail = reward_history[-window:]
    return statistics.mean(tail), statistics.pstdev(tail) if len(tail) > 1 else 0.0


class TickTracker:
    """Counts the calls made while waiting for the simulator and records the longest gap between them."""

    def __init__(self, tick_fn: Optional[Callable] = None):
        self.tick_fn = tick_fn
        self.window_start()

    def window_start(self):
        self.last = time.monotonic()
        self.max_gap = 0.0
        self.count = 0

    def __call__(self):
        now = time.monotonic()
        self.max_gap = max(self.max_gap, now - self.last)
        self.last = now
        self.count += 1
        if self.tick_fn is not None:
            self.tick_fn()


class RunProgress:
    """Console progress for a run: counts work units and prints how far the run is and the time left. Used as
    `with RunProgress(title, total_units) as rw: rw.step(label)`; `rw.tick()` is called while waiting for ns-3."""

    def __init__(self, title, total_units, every=25):
        self.title, self.total, self.done, self.every = title, max(1, int(total_units)), 0, every
        self.t0 = time.time()

    def __enter__(self):
        print(f"== {self.title}", flush=True)
        return self

    def step(self, label="", n=1):
        self.done += n
        if self.done % self.every == 0 or self.done == self.total:
            elapsed = time.time() - self.t0
            left = elapsed / self.done * (self.total - self.done)
            print(f"[progress] {self.done}/{self.total} {label} · {elapsed / 60:.1f} min elapsed, about {left / 60:.1f} min left",
                  flush=True)

    def tick(self):
        pass

    def __exit__(self, exc_type, exc, tb):
        minutes, seconds = divmod(int(time.time() - self.t0), 60)
        print(f"== {'finished' if exc_type is None else 'stopped'} after {minutes} min {seconds:02d} s: {self.title}", flush=True)
        return False


# ---------------------------------------------------------------- paired statistics

def wilcoxon_signed_rank(d):
    """Two-sided Wilcoxon signed-rank test; zeros dropped; normal approximation with tie correction and
    continuity correction. Returns (W+, n_nonzero, p). p = 1.0 when every difference is zero."""
    d = np.asarray(d, dtype=float)
    d = d[d != 0.0]
    n = d.size
    if n == 0:
        return 0.0, 0, 1.0
    a = np.abs(d)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(n)
    sorted_a = a[order]
    i = 0
    tie_term = 0.0
    while i < n:   # average ranks for ties
        j = i
        while j + 1 < n and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    w_plus = float(ranks[d > 0].sum())
    mean = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - tie_term / 48.0
    if var <= 0:
        return w_plus, n, 1.0
    z = (abs(w_plus - mean) - 0.5) / math.sqrt(var)
    z = max(z, 0.0)
    return w_plus, n, float(math.erfc(z / math.sqrt(2.0)))


def exact_wilcoxon_p(d):
    """Exact two-sided p for small samples without ties or zeros (used only by self_test)."""
    d = np.asarray(d, dtype=float)
    n = d.size
    ranks = np.argsort(np.argsort(np.abs(d))) + 1
    w_plus = int(ranks[d > 0].sum())
    counts = np.zeros(n * (n + 1) // 2 + 1)
    counts[0] = 1
    for r in range(1, n + 1):   # number of subsets of {1..r} with each rank sum
        new = counts.copy()
        new[r:] += counts[:-r]
        counts = new
    total = 2.0 ** n
    mean = n * (n + 1) / 4.0
    dev = abs(w_plus - mean)
    sums = np.arange(len(counts))
    return float(counts[np.abs(sums - mean) >= dev - 1e-9].sum() / total)


def self_test():
    rng = np.random.default_rng(1)
    worst = 0.0
    for trial in range(200):
        n = int(rng.integers(15, 26))
        d = rng.normal(rng.normal(0, 0.6), 1.0, size=n)
        _, _, p_norm = wilcoxon_signed_rank(d)
        worst = max(worst, abs(p_norm - exact_wilcoxon_p(d)))
    assert wilcoxon_signed_rank(np.zeros(10))[2] == 1.0
    _, n_nz, _ = wilcoxon_signed_rank([0, 0, 1, -2, 3])
    assert n_nz == 3
    print(f"[self-test] normal-approximation p vs exact p (n 15-25, 200 samples, no ties): "
          f"largest difference {worst:.4f}")
    return worst


def percentile_ci(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)
