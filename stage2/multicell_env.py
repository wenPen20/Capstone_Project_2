"""
multicell_env.py
----------------
The agent interface to the multi-cell simulator (multicell/multicell-sim.cc), through ns3-gym.

    env = MultiCellEnv(n_cells=5, n_ue=50, version="coordinated", episode_seed_fn=lambda i: 0 * 10000 + i + 1,
                       weights={"action": "swlb"}, reward_mult=2.0, reward_offset=1.2)
    obs = env.reset()                    # array (n_cells, obs_dim)
    obs, rewards, done, info = env.step(actions)   # rewards (n_cells,): own ("alone"), area ("alone_area"), shared
                                                   # ("alone_shared") or the team reward for every cell ("coordinated")
Versions:
  alone        own observation, own reward
  alone_area   own observation, AREA reward (the cell is charged its area's queue, lost traffic and low-SINR share,
               also when a neighbour serves its users)
  alone_shared own observation, SHARED reward ("acting alone" in the report): the area reward, with each serving
               cell's power and overflow also shared among the areas it serves (by served-demand share)
  coordinated  + the 2 nearest cells' mean area load and awake share, team reward
Observation per cell: area load, buffer, tier one-hot (4), area SINR, served UEs, own area is a hotspot (0/1), with
load balancing (--action=swlb) the own offset one-hot (3), and for "coordinated" the neighbours' mean area load and
neighbours awake: 14 inputs for the final coordinated runs.
The simulator settings (reward weights, nominalEff, the load-aware association, the hotspots and the Jain basis) come
from stage2/config_option1.json, whose "env_version" names the output folders; they are recorded in run_meta.json.

One ns-3 process per episode; each episode has its own simulation seed from episode_seed_fn(index).
The 200-step limit is a truncation (info["terminal"] is never true).
"""

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from agents import paths
from stage2.ns3_bridge import _GuardedNs3Env, NS3SimulationError

BINARY = paths.SIM_BINARY
SOURCE = paths.SIM_SOURCE
CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config_option1.json")
OBS_PER_CELL = 14   # simulator layout: 0-7 own, 8 hotspot flag, 9-10 neighbours, 11-13 own offset (one-hot)
VERSIONS = ("alone", "alone_area", "alone_shared", "coordinated")


def obs_columns(version, hotspots, swlb=False):
    """With the joint action (swlb) the own offset (3) follows the own values, before the neighbours: 12 / 14
    inputs (acting alone / coordinated) with hotspots; with sleep-wake only 9 / 11."""
    own = list(range(8)) + ([8] if hotspots else []) + ([11, 12, 13] if swlb else [])
    return own + ([9, 10] if version == "coordinated" else [])
VECTOR_KEYS = ("r", "tier", "switch", "load", "arr", "served", "dropped", "buffer", "power", "ues", "cSinr", "cSinr5",
               "aSinr", "aLow", "rA", "aBuf", "aDrop", "eff", "cap", "rS", "aPow", "util", "hot", "hoIn", "hoOut", "off")
UE_KEYS = ("assoc", "lbUe", "lbFrom", "bands")   # per-UE lists (assoc has n_ue values; the others may be empty); bands: 5 network counts
SIM_SETTINGS = ("wD", "wS", "wLb", "sinrThresholdDb", "nominalEff", "wP")   # reward weights, SINR threshold, C0 efficiency
SIM_SETTINGS_V3 = ("mlb", "mlbMargin", "mlbDwell", "mlbFreeFloor", "hotspotsMax", "hotFactor", "jainOn",   # association, hotspots, Jain basis
                   "action", "offsetDb",                                                                  # joint action
                   "assocSinrDb",   # the association rule's SINR floor (unset = sinrThresholdDb)
                   "rewardScale")   # all rewards times one constant (unset = 1.0)
POWER_TABLE = "Active 0.6 + 0.4 x min(1, arrivals); SM1 0.5; SM2 0.15; SM3 0.01"


def load_config():
    import json
    with open(CONFIG_FILE) as f:
        return json.load(f)


def default_reward_weights():
    """The simulator settings passed on the command line: reward weights, SINR threshold, nominalEff and the
    association, hotspot and Jain options."""
    cfg = load_config()
    return {k: cfg[k] for k in SIM_SETTINGS + SIM_SETTINGS_V3 if k in cfg}


ENV_VERSION = load_config()["env_version"]


def parse_info(info, n_cells):
    text = info.get("info", "") if isinstance(info, dict) else str(info)
    out = {}
    for part in str(text).split(";"):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        if k in VECTOR_KEYS:
            out[k] = np.array([float(x) for x in v.split(",")], dtype=float)
        elif k in UE_KEYS:
            out[k] = np.array([int(float(x)) for x in v.split(",") if x != ""], dtype=int)
        else:
            out[k] = float(v)
    missing = [k for k in VECTOR_KEYS if k not in out or len(out[k]) != n_cells]
    if missing:
        raise NS3SimulationError(f"multicell extra info is missing or malformed: {missing}")
    out["terminal"] = False
    return out


REWARD_KEYS = ("r", "rA", "rS")   # every reward an agent can learn from (cell, area, shared; + the team reward)


def positive_transform(info, mult=1.0, offset=0.0):
    """The positive reward (S5+ with mult 2, offset 1.2): every reward r -> mult x (offset + r), in place; the
    simulator's values are kept as <key>_raw. Applied on the Python side to the values the simulator reports, so the
    transform is exact (the simulator prints rewards with 6 significant digits); with the defaults (1, 0) every reward
    is unchanged exactly (1.0 x (0.0 + r) == r)."""
    info["team_raw"] = info["team"]
    info["team"] = mult * (offset + info["team"])
    for k in REWARD_KEYS:
        info[f"{k}_raw"] = info[k]
        info[k] = mult * (offset + info[k])
    return info


class MultiCellEnv:
    def __init__(self, n_cells=5, n_ue=90, version="alone", episode_seed_fn=None, port=5555, weights=None,
                 steps=200, sim_output="discard", timeout_s=120.0, tick_fn=None, reward_mult=1.0, reward_offset=0.0):
        if version not in VERSIONS:
            raise ValueError(f"version must be one of {list(VERSIONS)}")
        if not os.path.isfile(BINARY):
            raise NS3SimulationError(f"{BINARY} not built: ../ns3 build multicell/multicell-sim -j 4")
        if os.path.getmtime(SOURCE) > os.path.getmtime(BINARY):
            raise NS3SimulationError(f"{BINARY} is older than {SOURCE}: rebuild first")
        self.n_cells, self.n_ue, self.version, self.port, self.steps = n_cells, n_ue, version, port, steps
        self.reward_mult, self.reward_offset = float(reward_mult), float(reward_offset)   # positive reward transform; the defaults leave rewards unchanged
        if self.reward_mult <= 0:
            raise ValueError("reward_mult must be positive (a positive affine transform keeps the best policy)")
        self.weights = dict(default_reward_weights(), **(weights or {}))
        self.swlb = self.weights.get("action", "sw") == "swlb"
        self.n_actions = 12 if self.swlb else 4   # joint action: a = tier + 4 x offset index
        by_size = load_config().get("nominalEff_by_size", {}).get(f"cells{n_cells}_ue{n_ue}")
        if by_size is not None and "nominalEff" not in (weights or {}):
            self.weights["nominalEff"] = by_size   # the load calibration of this network size
        self.obs_cols = obs_columns(version, self.weights.get("hotspotsMax", 0) > 0, self.swlb)
        self.obs_dim = len(self.obs_cols)
        self.episode_seed_fn = episode_seed_fn or (lambda i: i + 1)
        self.sim_output, self.timeout_s = sim_output, timeout_s
        self.tick_fn = tick_fn   # called every step and while waiting for ns-3
        self.episode_index = -1
        self.current_sim_seed = None
        self._env = None
        self._t = 0

    def _sim_args(self, seed):
        return {"--simSeed": seed, "--nCells": self.n_cells, "--nUe": self.n_ue, "--steps": self.steps,
                **{f"--{k}": v for k, v in self.weights.items()}}

    def _obs(self, raw):
        a = np.asarray(raw, dtype=np.float32).reshape(self.n_cells, OBS_PER_CELL)
        return a[:, self.obs_cols].copy()

    def reset(self):
        if not os.path.isfile(BINARY):
            raise NS3SimulationError(f"The simulator program was not found at {BINARY}. Put this repository inside ns-3's "
                                     "scratch folder and build it (see README.md, Setup), or set CP2_NS3_ROOT / CP2_SIM_BINARY.")
        self.close()
        self.episode_index += 1
        self.current_sim_seed = int(self.episode_seed_fn(self.episode_index))
        self._env = _GuardedNs3Env(port=self.port, step_time=0.1, sim_seed=self.current_sim_seed,
                                   sim_args=self._sim_args(self.current_sim_seed), binary=BINARY,
                                   timeout_s=self.timeout_s, sim_output=self.sim_output, tick_fn=self.tick_fn)
        self._t = 0
        return self._obs(self._env.ns3ZmqBridge.get_obs())

    def step(self, tiers):
        obs, team, _, info = self._env.step(np.asarray(tiers, dtype=np.float32))
        self._t += 1
        if self.tick_fn is not None:
            self.tick_fn()
        info = positive_transform(parse_info(info, self.n_cells), self.reward_mult, self.reward_offset)
        info["sim_seed"] = self.current_sim_seed
        rewards = {"alone": info["r"], "alone_area": info["rA"], "alone_shared": info["rS"]}.get(self.version)
        rewards = rewards.copy() if rewards is not None else np.full(self.n_cells, info["team"])
        done = self._t >= self.steps
        return self._obs(obs), rewards, done, info

    def close(self):
        if self._env is not None:
            try:
                self._env.ns3ZmqBridge.close()
            finally:
                self._env = None
