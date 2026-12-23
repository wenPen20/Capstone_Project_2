"""
marl_lib.py
-----------
Playing episodes in the multi-cell environment, the per-episode network measures, and the evaluation of any policy
(trained agents and the always-on baseline) on a set of episode seeds. Used by marl_train.py, marl_baselines.py and
marl_demo.py.

Per-episode measures (units: C0 = one nominal cell-step of traffic; energy = sum of power x 0.1 s):
  team_reward (sum over steps), own_reward (sum over steps of the mean over cells), energy, served, arrivals (incl.
  demand of UEs with no transmitting cell), dropped, dropped_share = dropped / arrivals, ee = served / energy,
  sinr_mean_db / sinr_p5_db (per-step network values, averaged over the steps), low_sinr_share (UEs below the
  threshold), jain (awake cells; the index used in the team reward), switches (all cells), share of cell-steps in
  each tier, overflow steps, jain_arr / jain_util (Jain on the awake cells' arrivals / utilisation = served /
  capacity), mean_util (awake cells), reassociations (UE moves, all kinds) and lb_moves (the network's load-balancing
  moves) per episode, lb_reversed_10 (load-balancing moves after which the UE is back in the cell it left within the
  next 10 steps of the same episode), split into lb_reversed_10_tier (the cell left or the cell joined changed tier
  between the move and the return) and lb_reversed_10_notier (neither changed), offset_changes.
"""

import csv
import json
import os
import sys
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from agents import paths
from stage2.utils import git_info, now_str, sha256_file

RESULTS = paths.RESULTS_DIR
TIERS = ["active", "sm1", "sm2", "sm3"]
EPISODE_FIELDS = ["episode", "sim_seed", "steps", "team_reward", "team_reward_raw", "own_reward", "energy", "served", "arrivals",
                  "dropped", "dropped_share", "ee", "sinr_mean_db", "sinr_p5_db", "low_sinr_share", "jain", "switches",
                  "overflow_steps", "no_service_steps", "share_active", "share_sm1", "share_sm2", "share_sm3", "mean_buffer",
                  "jain_arr", "jain_util", "mean_util", "reassociations", "lb_moves", "lb_reversed_10",
                  "lb_reversed_10_tier", "lb_reversed_10_notier", "offset_changes", "wall_s"]
STEP_FIELDS = ["episode", "step", "cell", "tier", "switch", "load", "arr", "served", "dropped", "buffer", "power",
               "ues", "cSinr", "cSinr5", "aSinr", "aLow", "r", "team", "team_raw", "jain", "sinrMean", "sinrP5",
               "hot", "eff", "cap", "util", "hoIn", "hoOut", "moves", "movesLb", "jainArr", "jainUtil",
               "off"]


def _mean_valid(values):
    v = [x for x in values if x > -99.0]
    return float(np.mean(v)) if v else float("nan")


def lb_reversed(rows, window):
    """Load-balancing moves (step t: UE u left cell s for cell n) with u back in s at the first step k in t+1 ..
    t+window. Returns (all, with a tier change of s or n at a step t+1 .. k vs step t, without)."""
    n = tier = 0
    for t, x in enumerate(rows):
        for u, s in zip(x["lbUe"], x["lbFrom"]):
            dest = x["assoc"][u]
            back = next((k for k in range(t + 1, min(len(rows), t + 1 + window)) if rows[k]["assoc"][u] == s), None)
            if back is None:
                continue
            n += 1
            tier += any(rows[k]["tier"][c] != x["tier"][c] for k in range(t + 1, back + 1) for c in (s, dest))
    return n, tier, n - tier


def episode_seed(run_seed, index):
    """Simulation seed of an episode: seed x 10000 + episode (episode = 1, 2, ...)."""
    return run_seed * 10000 + index + 1


class EpisodeStats:
    def __init__(self, n_cells):
        self.n = n_cells
        self.rows = []

    def add(self, info):
        self.rows.append(info)

    def summary(self, episode, sim_seed, wall_s):
        r = self.rows
        tiers = np.array([x["tier"] for x in r])
        energy = sum(x["power"].sum() for x in r) * 0.1
        served = sum(x["served"].sum() for x in r)
        dropped = sum(x["dropped"].sum() for x in r)
        arrivals = sum(x["arr"].sum() + x["unserved"] for x in r)
        out = {"episode": episode, "sim_seed": sim_seed, "steps": len(r),
               "team_reward": sum(x["team"] for x in r), "own_reward": sum(x["r"].mean() for x in r),
               "team_reward_raw": sum(x.get("team_raw", x["team"]) for x in r),   # the simulator's (S5-scale) team reward; = team_reward unless --reward-mult/-offset
               "energy": energy, "served": served, "arrivals": arrivals, "dropped": dropped,
               "dropped_share": dropped / arrivals if arrivals > 0 else 0.0, "ee": served / energy if energy > 0 else 0.0,
               # SINR of the SERVED UEs; steps with no served UE (simulator placeholder -100 dB) are skipped and
               # counted in no_service_steps; unserved UEs are in low_sinr_share
               "sinr_mean_db": _mean_valid([x["sinrMean"] for x in r]),
               "sinr_p5_db": _mean_valid([x["sinrP5"] for x in r]),
               "no_service_steps": float(sum(1 for x in r if x["sinrMean"] <= -99.0)),
               "low_sinr_share": float(np.mean([x["lowShare"] for x in r])),
               "jain": float(np.mean([x["jain"] for x in r])), "switches": float(sum(x["switch"].sum() for x in r)),
               "overflow_steps": float(sum((x["buffer"] > 0.9).sum() for x in r)),
               "mean_buffer": float(np.mean([x["buffer"].mean() for x in r])),
               "jain_arr": float(np.mean([x["jainArr"] for x in r])), "jain_util": float(np.mean([x["jainUtil"] for x in r])),
               "mean_util": _mean_valid([x["util"][x["tier"] != 3].mean() if (x["tier"] != 3).any() else -100.0 for x in r]),
               "reassociations": float(sum(x["moves"] for x in r)), "lb_moves": float(sum(x["movesLb"] for x in r)),
               **dict(zip(("lb_reversed_10", "lb_reversed_10_tier", "lb_reversed_10_notier"),
                          map(float, lb_reversed(r, 10)))),
               "offset_changes": float(sum(x.get("offSw", 0.0) for x in r)),   # c1-v4 (0 with --action=sw)
               "wall_s": wall_s}
        for t, name in enumerate(TIERS):
            out[f"share_{name}"] = float((tiers == t).mean())
        return out

    def step_rows(self, episode):
        rows = []
        for s, x in enumerate(self.rows, 1):
            for c in range(self.n):
                rows.append({"episode": episode, "step": s, "cell": c,
                             **{k: x[k] for k in ("team", "jain", "sinrMean", "sinrP5", "moves", "movesLb", "jainArr",
                                                  "jainUtil") if k in x},
                             "team_raw": x.get("team_raw", x["team"]),
                             **{k: x[k][c] for k in ("tier", "switch", "load", "arr", "served", "dropped", "buffer",
                                                     "power", "ues", "cSinr", "cSinr5", "aSinr", "aLow", "r", "hot", "eff",
                                                     "cap", "util", "hoIn", "hoOut", "off") if k in x}})
        return rows


def play_episode(env, policy_fn, on_step=None):
    """policy_fn(obs (n_cells, dim)) -> tiers (n_cells,). Returns (EpisodeStats, wall seconds)."""
    t0 = time.perf_counter()
    obs = env.reset()
    stats = EpisodeStats(env.n_cells)
    done = False
    while not done:
        a = policy_fn(obs)
        obs2, rewards, done, info = env.step(a)
        stats.add(info)
        if on_step is not None:
            on_step(obs, a, rewards, obs2, info)
        obs = obs2
    return stats, time.perf_counter() - t0


def evaluate(env_factory, policy_fn, seed, n_episodes, out_dir, meta, write_steps=True):
    """Play n_episodes on sim seeds seed x 10000 + 1..n; write episode_metrics.csv, [steps.csv], eval_summary.json."""
    os.makedirs(out_dir, exist_ok=False)
    env = env_factory(lambda i: episode_seed(seed, i))
    episodes, steps = [], []
    try:
        for k in range(n_episodes):
            stats, wall = play_episode(env, policy_fn)
            episodes.append(stats.summary(k + 1, env.current_sim_seed, wall))
            if write_steps:
                steps += stats.step_rows(k + 1)
    finally:
        env.close()
    write_csv(os.path.join(out_dir, "episode_metrics.csv"), episodes, EPISODE_FIELDS)
    if write_steps:
        write_csv(os.path.join(out_dir, "steps.csv"), steps, STEP_FIELDS)
    summary = dict(meta)
    summary.update(aggregate(episodes))
    summary.update({"seed": seed, "episodes": n_episodes, "sim_seeds": [e["sim_seed"] for e in episodes],
                    "created": now_str(), **git_info()})
    write_json(os.path.join(out_dir, "eval_summary.json"), summary)
    return summary


def aggregate(episodes):
    """Totals / means over episodes (the W4 'total' definitions for shares and EE)."""
    tot = lambda k: sum(e[k] for e in episodes)
    mean = lambda k: float(np.mean([e[k] for e in episodes]))
    return {"mean_team_reward": mean("team_reward"), "mean_own_reward": mean("own_reward"),
            **({"mean_team_reward_raw": mean("team_reward_raw")} if "team_reward_raw" in episodes[0] else {}), "energy_total": tot("energy"),
            "served_total": tot("served"), "arrivals_total": tot("arrivals"), "dropped_total": tot("dropped"),
            "dropped_share_total": tot("dropped") / tot("arrivals") if tot("arrivals") > 0 else 0.0,
            "ee_total": tot("served") / tot("energy") if tot("energy") > 0 else 0.0,
            "sinr_mean_db": float(np.nanmean([e["sinr_mean_db"] for e in episodes])),
            "sinr_p5_db": float(np.nanmean([e["sinr_p5_db"] for e in episodes])),
            "no_service_steps_per_episode": mean("no_service_steps"),
            "low_sinr_share": mean("low_sinr_share"), "jain": mean("jain"), "switches_per_episode": mean("switches"),
            "overflow_steps_per_episode": mean("overflow_steps"), "mean_buffer": mean("mean_buffer"),
            "jain_arr": mean("jain_arr"), "jain_util": mean("jain_util"), "mean_util": mean("mean_util"),
            "reassociations_per_episode": mean("reassociations"), "lb_moves_per_episode": mean("lb_moves"),
            "offset_changes_per_episode": mean("offset_changes"),
            **{f"{k}_share": tot(k) / tot("lb_moves") if tot("lb_moves") > 0 else 0.0
               for k in ("lb_reversed_10", "lb_reversed_10_tier", "lb_reversed_10_notier")},
            **{f"share_{t}": mean(f"share_{t}") for t in TIERS}}


def write_csv(path, rows, fields=None):
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def write_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=float)


def env_meta(env):
    from stage2 import multicell_env as me
    return {"env": "multi-cell environment (multicell/multicell-sim.cc)", "env_version": me.ENV_VERSION,
            "n_cells": env.n_cells, "n_ue": env.n_ue, "version": env.version, "obs_dim": env.obs_dim,
            "reward_weights": env.weights,
            "reward_transform": {"mult": getattr(env, "reward_mult", 1.0), "offset": getattr(env, "reward_offset", 0.0),
                                 "form": "r+ = mult x (offset + r) for the cell, area, shared and team rewards (Python side)"},
            "config_file": os.path.relpath(me.CONFIG_FILE, paths.ROOT),
            "config": me.load_config(), "power_table": me.POWER_TABLE, "episode_steps": env.steps,
            "source_sha256": sha256_file(me.SOURCE),
            "episode_sim_seed_formula": "seed x 10000 + episode (episode = 1, 2, ...)"}
