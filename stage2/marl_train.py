"""
marl_train.py
-------------
Trains one algorithm in the multi-cell environment: one agent per cell, one shared model for all cells (parameter
sharing). Each run trains on its training seed, saves a checkpoint every --checkpoint-every episodes, plays every
checkpoint greedily on the validation seeds, keeps the best one as the selected model and tests it on the test seeds.

    python stage2/marl_train.py --algo=ppo_std --version=coordinated --action=swlb --cells=5 --ues=50 \
        --variant=S5pos --reward-mult=2 --reward-offset=1.2

--algo      double_dqn  one gradient update per environment step, every cell's transition into one replay buffer
            ppo_std     standard PPO (agents/ppo_std.py); a rollout is 2,000 agent transitions per update (with 5 cells,
                        2 episodes); GAE per cell trajectory; the 200-step limit is a truncation (bootstrap from V(s_200))
            tabular     tabular Q-learning with one shared Q-table; --tab-q0 (start value of every entry), --tab-alpha
                        (learning rate), --tab-bins=bins-v3 | bins-v3-small (state binning, see TABULAR_SMALL_RULE)
--version   alone | alone_area | alone_shared ("acting alone") | coordinated (team reward + neighbours' inputs)
--action    sw (sleep level only, 4 actions) | swlb (sleep level x load-balancing offset, 12 actions; folders *_swlb)
--offset-db the offset step in dB (default: offsetDb in stage2/config_option1.json, 6 dB)
--variant   a name for the setting: the output goes to <algo>_<variant>[_swlb]/
--reward-mult --reward-offset   every reward r becomes mult x (offset + r) (the positive reward of the final runs:
            --reward-mult=2 --reward-offset=1.2); the episode metrics keep both team_reward and team_reward_raw
--wP --wD --wS --wLb --sinr-threshold --assoc-sinr --reward-scale   reward settings (defaults: stage2/config_option1.json)
--run-type  full   (default: seeds 0, 1, 2 one after another, 1,000 episodes, checkpoints every 100, validation seeds
                   200-202 x 10 episodes, test seeds 100-102 x 50 episodes)
            sweep  (reward-weight sweep: seed 0, 1,000 episodes, validation only, no test; --setting=<name>)
            smoke  (a short test run: seed 0, 5 episodes; any value can be changed, e.g. --episodes=2)
--seeds / --seed, --episodes, --checkpoint-every, --val-episodes, --test-episodes, --port (5555), --torch-threads (2)
--eps-decay-fraction (0.6)  Double DQN and Tabular: epsilon 1.0 -> 0.01 over this fraction of the episodes
--ddqn-update-every=K       Double DQN: one gradient update every K environment steps (default 1)
--train-only                train and save the checkpoints only; later --eval-only --checkpoints=episode_100,... --seed=k
                            validates those checkpoints, and --eval-only --select-test --seed=k chooses one and tests it
Output: results/<run-type>/<environment version>/<algo>[_<variant>][_swlb]/<version>/cells<N>_ue<U>/seed<k>/
(run_meta.json, episode_metrics.csv, checkpoints/, validation/, selection.json, selected.pt / selected.pkl,
test_heldout_seed<t>/); one row per run in results/<run-type>/<environment version>/stage2_runs_log.csv.
"""

import json
import os
import pickle
import random
import shutil
import sys
import time
import traceback
from collections import defaultdict

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from stage2.utils import (check_torch_threads, DEFAULT_HYPERPARAMS, compute_plateau_stats, PLATEAU_WINDOW, check_one_run_at_a_time,
                          git_info, now_str, TickTracker, append_csv_row, RunProgress)
from stage2.multicell_env import MultiCellEnv, ENV_VERSION
from stage2.marl_lib import (RESULTS, EPISODE_FIELDS, play_episode, evaluate, episode_seed, write_csv,
                             write_json, env_meta)

TRAINING_SEEDS, VALIDATION_SEED, TEST_SEED = [0, 1, 2], 200, 100
ALGOS = ("double_dqn", "ppo_std", "tabular")


# ---------------------------------------------------------------- tabular state

TABULAR_BINS = "bins-v3"
TABULAR_RULE = ("load: 5 bins of [0, 1]; buffer: 5 bins; tier: 4; area SINR: 2 (< 8 dB | >= 8 dB, "
                "i.e. (dB + 10) / 40 < 0.45); served UEs: 2 (< 18 | >= 18, i.e. UEs / 36 < 0.5); own area is a hotspot: 2 "
                "(when the observation has the flag); coordinated only: neighbours' mean area load 2 (< 0.5 | >= 0.5), "
                "neighbours awake 2 (both awake | not both); with load balancing also the own offset 3")
TABULAR_SMALL_RULE = ("bins-v3-small: load: 5 bins of [0, 1]; buffer: 5 bins; tier: 4; "
                      "area SINR: 2 (< 8 dB | >= 8 dB); coordinated only: neighbours' mean area load 2, neighbours awake 2 "
                      "(no served-UEs or hotspot bins): 200 / 800 states")
TAB = {"bins": TABULAR_BINS, "q0": 0.0, "alpha": None}   # set from the command line (--tab-*)


def tabular_state(o, coordinated):
    """o: one cell's observation row -> a hashable state (binning: TABULAR_RULE / TABULAR_SMALL_RULE)."""
    load = min(4, int(o[0] * 5))
    buf = min(4, int(o[1] * 5))
    tier = int(np.argmax(o[2:6]))
    sinr = 0 if o[6] < 0.45 else 1                                   # (dB + 10) / 40 < 0.45  <=>  SINR < 8 dB
    ues = 0 if o[7] < 0.5 else 1                                     # served UEs / 36 < 0.5  <=>  < 18 UEs
    if TAB["bins"] == "bins-v3-small":
        s = (load, buf, tier, sinr)
    else:
        s = (load, buf, tier, sinr, ues)
        if len(o) in (9, 11):                                        # own area is a hotspot
            s += (int(o[8] >= 0.5),)
    if len(o) in (12, 14):                                           # with load balancing: own offset (one-hot at 9-11)
        s += (int(np.argmax(o[9:12])),)
    if coordinated:
        s += (0 if o[-2] < 0.5 else 1, 1 if o[-1] >= 0.999 else 0)
    return s


# ---------------------------------------------------------------- greedy policies (validation / test)

def greedy_policy(algo, model, coordinated):
    import torch
    if algo == "tabular":
        def policy(obs):   # unvisited states act Active (with --action=swlb: Active, 0 dB offset = action 4)
            unvisited = 4 if obs.shape[1] in (12, 14) else 0
            return np.array([int(np.argmax(model[tabular_state(r, coordinated)])) if tabular_state(r, coordinated) in model
                             else unvisited for r in obs], dtype=np.float32)
        return policy

    def policy(obs):
        with torch.no_grad():
            out = model(torch.as_tensor(obs, dtype=torch.float32))
            logits = out[0] if isinstance(out, tuple) else out
            return logits.argmax(dim=1).numpy().astype(np.float32)
    return policy


def load_model(algo, path, obs_dim, hp, n_actions=4):
    import torch
    if algo == "tabular":
        with open(path, "rb") as f:
            return pickle.load(f)
    if algo == "double_dqn":
        from agents.double_dqn import QNetwork
        net = QNetwork(obs_dim, n_actions, tuple(hp["hidden_layers"]))
    else:
        from agents.ppo_std import ActorCriticStd
        net = ActorCriticStd(obs_dim, n_actions, tuple(hp["hidden_layers"]))
    net.load_state_dict(torch.load(path, map_location="cpu"))
    net.eval()
    return net


# ---------------------------------------------------------------- training loops

def train_double_dqn(o, env, hp, run_dir, log):
    import torch
    from agents.double_dqn import DoubleDQNAgent
    decay = max(1, int(round(o["eps_decay_fraction"] * o["episodes"])))
    every = o["ddqn_update_every"]   # 1 = one update per environment step (the default, unchanged)
    agent = DoubleDQNAgent(obs_dim=env.obs_dim, n_actions=env.n_actions, lr=hp["learning_rate"], gamma=hp["gamma"],
                           buffer_size=hp["replay_buffer_size"], target_update_freq=hp["target_update_freq"],
                           eps_start=hp["epsilon_start"], eps_end=hp["epsilon_end"], eps_decay_steps=decay * env.steps // every,
                           hidden_layers=tuple(hp["hidden_layers"]))
    env_steps = {"n": 0}

    def on_step(obs, a, rewards, obs2, info):
        for c in range(env.n_cells):
            agent.store(obs[c], int(a[c]), float(rewards[c]), obs2[c], False)   # time limit = truncation
        env_steps["n"] += 1
        if env_steps["n"] % every == 0:
            agent.update()

    def act(obs):
        return np.array([agent.act(obs[c]) for c in range(env.n_cells)], dtype=np.float32)

    for ep in range(o["episodes"]):
        stats, wall = play_episode(env, act, on_step)
        log(ep, stats, wall, {"epsilon": agent.epsilon()})
        if (ep + 1) % o["checkpoint_every"] == 0:
            torch.save(agent.q_net.state_dict(), os.path.join(run_dir, "checkpoints", f"episode_{ep + 1}.pt"))
    if every == 1:
        return {"epsilon_decay_episodes": decay, "updates": "one gradient update per environment step"}
    return {"epsilon_decay_episodes": decay, "updates": f"one gradient update every {every} environment steps",
            "ddqn_update_every": every, "gradient_updates": agent.steps, "epsilon_decay_updates": decay * env.steps // every}


def train_tabular(o, env, hp, run_dir, log):
    from agents.tabular_q_learning import TabularQAgent
    decay = max(1, int(round(o["eps_decay_fraction"] * o["episodes"])))
    coordinated = o["version"] == "coordinated"
    agent = TabularQAgent(n_actions=env.n_actions, alpha=hp["alpha"], gamma=hp["gamma"], eps_start=hp["epsilon_start"],
                          eps_end=hp["epsilon_end"], eps_decay_episodes=decay)
    q0 = float(hp["q_init"])
    if q0 != 0.0:
        agent.Q = defaultdict(lambda: np.full(env.n_actions, q0))
    ep_ref = {"ep": 0}

    def on_step(obs, a, rewards, obs2, info):
        for c in range(env.n_cells):
            agent.update(tabular_state(obs[c], coordinated), int(a[c]), float(rewards[c]),
                         tabular_state(obs2[c], coordinated), False)

    def act(obs):
        return np.array([agent.act(tabular_state(obs[c], coordinated), ep_ref["ep"]) for c in range(env.n_cells)],
                        dtype=np.float32)

    for ep in range(o["episodes"]):
        ep_ref["ep"] = ep
        stats, wall = play_episode(env, act, on_step)
        log(ep, stats, wall, {"epsilon": agent.epsilon(ep), "visited_states": len(agent.Q)})
        if (ep + 1) % o["checkpoint_every"] == 0:
            with open(os.path.join(run_dir, "checkpoints", f"episode_{ep + 1}.pkl"), "wb") as f:
                pickle.dump(dict(agent.Q), f)
    small = TAB["bins"] == "bins-v3-small"
    n_states = ((200 if small else 400 * (2 if env.obs_dim in (9, 11) else 1)) * (4 if coordinated else 1)
                * (3 if env.swlb else 1))   # c1-v4 swlb: x 3 offsets
    return {"epsilon_decay_episodes": decay, "tabular_bins": TAB["bins"],
            "tabular_state": TABULAR_SMALL_RULE if small else TABULAR_RULE,
            "tabular_states": n_states, "visited_states_at_end": len(agent.Q)}


def train_ppo_std(o, env, hp, run_dir, log):
    import torch
    from agents.ppo_std import PPOStdAgent
    agent = PPOStdAgent(env.obs_dim, env.n_actions, hp)
    eps_per_update = max(1, int(round(hp["rollout_steps"] / (env.n_cells * env.steps))))
    buf = {"S": [], "A": [], "LP": [], "ADV": [], "RET": []}
    updates = []
    for ep in range(o["episodes"]):
        traj = {c: {"S": [], "A": [], "LP": [], "R": [], "V": []} for c in range(env.n_cells)}
        last_obs = {}

        def act(obs):
            a = np.zeros(env.n_cells, dtype=np.float32)
            for c in range(env.n_cells):
                ac, lp, v = agent.act(obs[c])
                t = traj[c]
                t["S"].append(np.array(obs[c], dtype=np.float32)); t["A"].append(ac); t["LP"].append(lp); t["V"].append(v)
                a[c] = ac
            return a

        def on_step(obs, a, rewards, obs2, info):
            for c in range(env.n_cells):
                traj[c]["R"].append(float(rewards[c]))
            last_obs["s"] = obs2

        stats, wall = play_episode(env, act, on_step)
        for c in range(env.n_cells):          # one trajectory per cell; truncated at 200 steps -> bootstrap V(s_200)
            t = traj[c]
            T = len(t["R"])
            ends = [0.0] * (T - 1) + [1.0]
            boots = [0.0] * (T - 1) + [agent.value(last_obs["s"][c])]
            adv, ret = agent.gae(t["R"], t["V"], ends, [0.0] * T, boots, 0.0)
            buf["S"] += t["S"]; buf["A"] += t["A"]; buf["LP"] += t["LP"]; buf["ADV"] += list(adv); buf["RET"] += list(ret)
        extra = {}
        if (ep + 1) % eps_per_update == 0 or ep + 1 == o["episodes"]:
            st = agent.update(buf["S"], buf["A"], buf["LP"], np.array(buf["ADV"]), np.array(buf["RET"]))
            updates.append({"update": len(updates) + 1, "episode": ep + 1, "transitions": len(buf["S"]), **st})
            extra = {"entropy": st["entropy_before_update"]}
            buf = {k: [] for k in buf}
        log(ep, stats, wall, extra)
        if (ep + 1) % o["checkpoint_every"] == 0:
            torch.save(agent.net.state_dict(), os.path.join(run_dir, "checkpoints", f"episode_{ep + 1}.pt"))
    write_csv(os.path.join(run_dir, "ppo_updates.csv"), updates)
    return {"rollout": f"{eps_per_update} episodes x {env.n_cells} cells x {env.steps} steps = "
                       f"{eps_per_update * env.n_cells * env.steps} agent transitions per update "
                       f"(standard setting rollout_steps = {hp['rollout_steps']})",
            "episodes_per_update": eps_per_update, "updates": len(updates)}


# ---------------------------------------------------------------- main

RUN_DEFAULTS = {   # run type -> defaults (any can be overridden on the command line)
    "smoke": {"seeds": [0], "episodes": 5, "checkpoint_every": 5, "val_seeds": [200], "val_episodes": 1,
              "test_seeds": [100], "test_episodes": 2},
    "full": {"seeds": [0, 1, 2], "episodes": 1000, "checkpoint_every": 100, "val_seeds": [200, 201, 202],
             "val_episodes": 10, "test_seeds": [100, 101, 102], "test_episodes": 50},
    "sweep": {"seeds": [0], "episodes": 1000, "checkpoint_every": 100, "val_seeds": [200, 201, 202],
              "val_episodes": 10, "test_seeds": [], "test_episodes": 0},   # no test in the sweep
}
WEIGHT_FLAGS = {"wp": "wP", "wd": "wD", "ws": "wS", "wlb": "wLb", "sinr_threshold": "sinrThresholdDb",
                "assoc_sinr": "assocSinrDb", "reward_scale": "rewardScale"}   # command-line option -> simulator setting


def parse(argv):
    o = {"algo": None, "version": None, "cells": 5, "ues": 50, "port": 5555, "torch_threads": 2,
         "run_type": "full", "eps_decay_fraction": 0.6, "ddqn_update_every": 1}
    given = {}
    for a in argv:
        k, _, v = a.lstrip("-").partition("=")
        k = k.replace("-", "_")
        if k in ("no_gui", "no_keep_awake"):   # accepted for older commands; the scripts have no window
            pass
        elif k in ("train_only", "eval_only", "select_test"):
            o[k] = True
        elif k == "checkpoints":
            o["checkpoints"] = [x.strip() for x in v.split(",") if x.strip()]
        elif k in ("cells", "ues", "port"):
            o[k] = int(v)
        elif k in ("episodes", "checkpoint_every", "val_episodes", "test_episodes"):
            given[k] = int(v)
        elif k in ("seeds", "val_seeds", "test_seeds"):
            given[k] = [int(x) for x in v.split(",") if x.strip()]
        elif k == "seed":
            given["seeds"] = [int(v)]
        elif k == "torch_threads":
            o[k] = check_torch_threads(v)
        elif k == "eps_decay_fraction":
            o[k] = float(v)
        elif k in ("algo", "version", "run_type", "variant", "action", "setting"):
            o[k] = v
        elif k in ("reward_mult", "reward_offset"):   # the positive reward transform (Python side)
            o[k] = float(v)
        elif k.lower() in WEIGHT_FLAGS:   # reward weights and thresholds
            o.setdefault("weights", {})[WEIGHT_FLAGS[k.lower()]] = float(v)
        elif k == "offset_db":   # c1-v4 swlb: offset step (dB); with a non-default value use --variant to name the folder
            o[k] = float(v)
        elif k == "ddqn_update_every":   # Double DQN: one update every K environment steps
            o[k] = int(v)
        elif k == "tab_q0":
            TAB["q0"] = float(v)
        elif k == "tab_alpha":
            TAB["alpha"] = float(v)
        elif k == "tab_bins":
            if v not in (TABULAR_BINS, "bins-v3-small"):
                raise SystemExit(f"--tab-bins must be {TABULAR_BINS} or bins-v3-small")
            TAB["bins"] = v
        else:
            raise SystemExit(__doc__)
    o.setdefault("action", "sw")
    if o["action"] not in ("sw", "swlb"):
        raise SystemExit("--action must be sw or swlb")
    o["algo_dir"] = o["algo"] + (f"_{o['variant']}" if o.get("variant") else "") + ("_swlb" if o["action"] == "swlb" else "")
    if o["run_type"] not in RUN_DEFAULTS:
        raise SystemExit(f"--run-type must be one of {list(RUN_DEFAULTS)}")
    o.update(RUN_DEFAULTS[o["run_type"]])
    o.update(given)
    if o["algo"] not in ALGOS or o["version"] not in ("alone", "alone_area", "alone_shared", "coordinated"):
        raise SystemExit("--algo=double_dqn|ppo_std|tabular and --version=alone|alone_area|alone_shared|coordinated are required")
    if any(x not in TRAINING_SEEDS for x in o["seeds"]):
        raise SystemExit(f"training seeds must be from {TRAINING_SEEDS} ")
    if any(x not in (200, 201, 202) for x in o["val_seeds"]) or any(x not in (100, 101, 102) for x in o["test_seeds"]):
        raise SystemExit("validation seeds must be from 200-202 and test seeds from 100-102")
    if (o["run_type"] == "sweep") != bool(o.get("setting")):
        raise SystemExit("--setting=<name> goes with --run-type=sweep (and only with it)")
    if o["run_type"] == "sweep" and o["test_seeds"]:
        raise SystemExit("the sweep uses no test seeds")
    if o.get("train_only") and o.get("eval_only"):
        raise SystemExit("--train-only and --eval-only exclude each other")
    if o.get("eval_only") and bool(o.get("checkpoints")) == bool(o.get("select_test")):
        raise SystemExit("--eval-only needs --checkpoints=<names> (validate those) or --select-test (choose + TEST)")
    if (o.get("checkpoints") or o.get("select_test")) and not o.get("eval_only"):
        raise SystemExit("--checkpoints / --select-test go with --eval-only")
    if o.get("eval_only") and len(o["seeds"]) != 1:
        raise SystemExit("--eval-only: one training seed per command (--seed=k)")
    return o


def env_root(o):
    """results/<run-type>/<environment version>/"""
    return os.path.join(RESULTS, o["run_type"], ENV_VERSION)


def runs_log(o):
    return os.path.join(env_root(o), "stage2_runs_log.csv")


def cells_dir(o):
    """.../cells<N>_ue<U>[/<setting>] (the sweep adds the grid setting's name)."""
    return os.path.join(env_root(o), o["algo_dir"], o["version"], f"cells{o['cells']}_ue{o['ues']}",
                        *([o["setting"]] if o.get("setting") else []))


def run_one(o, seed, rw, tick):
    import torch
    run_dir = os.path.join(cells_dir(o), f"seed{seed}")
    if o.get("eval_only"):   # evaluate a run trained with --train-only
        if not os.path.isfile(os.path.join(run_dir, "run_meta.json")):
            raise SystemExit(f"{run_dir}: no trained run to evaluate")
    else:
        if os.path.exists(run_dir):
            if o["run_type"] != "smoke":
                raise SystemExit(f"{run_dir} exists; refusing to overwrite.")
            shutil.rmtree(run_dir)
        os.makedirs(os.path.join(run_dir, "checkpoints"))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    def make_env(seed_fn):
        return MultiCellEnv(n_cells=o["cells"], n_ue=o["ues"], version=o["version"], episode_seed_fn=seed_fn,
                            port=o["port"], tick_fn=tick, reward_mult=o.get("reward_mult", 1.0), reward_offset=o.get("reward_offset", 0.0),
                            weights={"action": o["action"], **({"offsetDb": o["offset_db"]} if "offset_db" in o else {}),
                                     **o.get("weights", {})})

    def meta_of(e):
        return env_meta(e)

    env = make_env(lambda i: episode_seed(seed, i))
    if o["algo"] == "ppo_std":
        from agents.ppo_std import default_hyperparams
        hp = default_hyperparams()
    else:
        hp = dict(DEFAULT_HYPERPARAMS[o["algo"]])
    if o["algo"] == "tabular":
        hp.update(q_init=TAB["q0"], state_bins=TAB["bins"], **({"alpha": TAB["alpha"]} if TAB["alpha"] is not None else {}))
    label = {"smoke": "SHORT TEST RUN (not a result)",
             "sweep": "SWEEP (validation only; one training seed)"}.get(o["run_type"], "FULL RUN (5-cell multi-agent environment)")
    t0 = time.time()
    if o.get("eval_only"):
        meta = json.load(open(os.path.join(run_dir, "run_meta.json")))
        if meta.get("status") not in ("trained", "evaluating"):
            raise SystemExit(f"{run_dir}: status {meta.get('status')!r}; --eval-only needs a run made with --train-only")
    else:
        meta = {"label": label, "status": "running", "algo": f"{o['algo']} (one shared model for all cells)",
                "variant": o.get("variant"), **({"setting": o["setting"]} if o.get("setting") else {}),
                "run_type": o["run_type"], **meta_of(env), "seed": seed, "episodes": o["episodes"],
                "hyperparameters": {k: (list(v) if isinstance(v, tuple) else v) for k, v in hp.items()},
                "eps_decay_fraction": o["eps_decay_fraction"], "torch_threads": o["torch_threads"],
                "checkpoint_every": o["checkpoint_every"], "python_numpy_torch_seed": seed,
                "torch_threads": {"intra_op": torch.get_num_threads(), "inter_op": torch.get_num_interop_threads()},
                "validation": {"seeds": o["val_seeds"], "episodes_per_seed": o["val_episodes"],
                               "score": "mean team reward per episode over all validation episodes"},
                "test": {"seeds": o["test_seeds"], "episodes_per_seed": o["test_episodes"]}, "start_time": now_str(), **git_info()}
        write_json(os.path.join(run_dir, "run_meta.json"), meta)
    episodes = []
    tick.window_start()
    try:
        if not o.get("eval_only"):
            def log(ep, stats, wall, extra):
                row = stats.summary(ep + 1, env.current_sim_seed, wall)
                row.update(extra)
                episodes.append(row)
                rw.step(f"{o['algo']}/{o['version']} seed {seed}: training")
                if (ep + 1) % (10 if o["episodes"] <= 300 else 50) == 0:
                    last = episodes[-10:]
                    print(f"[{o['algo']}/{o['version']} seed {seed}] episode {ep + 1}/{o['episodes']}  team "
                          f"{np.mean([e['team_reward'] for e in last]):8.2f}  energy {np.mean([e['energy'] for e in last]):6.2f}  "
                          f"dropped {100 * np.mean([e['dropped_share'] for e in last]):5.2f}%  "
                          f"({(time.time() - t0) / 60:.1f} min)", flush=True)

            algo_meta = {"double_dqn": train_double_dqn, "ppo_std": train_ppo_std, "tabular": train_tabular}[o["algo"]](
                o, env, hp, run_dir, log)
            env.close()
            write_csv(os.path.join(run_dir, "episode_metrics.csv"), episodes,
                      EPISODE_FIELDS + [k for k in episodes[0] if k not in EPISODE_FIELDS])
            t_train = time.time() - t0
            # sanity checks: episode count, the sim-seed formula, every episode complete
            expected = [episode_seed(seed, i) for i in range(o["episodes"])]
            if len(episodes) != o["episodes"]:
                raise RuntimeError(f"expected {o['episodes']} training episodes, got {len(episodes)}")
            if [e["sim_seed"] for e in episodes] != expected:
                raise RuntimeError("training episode sim seeds do not follow seed x 10000 + episode")
            team = [e["team_reward"] for e in episodes]
            own = [e["own_reward"] for e in episodes]
            p_team, s_team = compute_plateau_stats(team)
            p_own, s_own = compute_plateau_stats(own)
            meta.update({"training_seconds": round(t_train, 1), "seconds_per_training_episode": round(t_train / o["episodes"], 3),
                         "episode_sim_seed_first": expected[0], "episode_sim_seed_last": expected[-1],
                         "all_episodes_complete": all(e["steps"] == env.steps for e in episodes),
                         "plateau_window_episodes": min(PLATEAU_WINDOW, len(team)),
                         "plateau_mean_team_reward": p_team, "plateau_std_team_reward": s_team,
                         "plateau_mean_own_reward": p_own, "plateau_std_own_reward": s_own,
                         "gui_tick_count": tick.count, "gui_max_gap_between_ticks_s": round(tick.max_gap, 3), **algo_meta})
            print(f"[{o['algo']}/{o['version']} seed {seed}] plateau team={p_team:.2f} (last {min(PLATEAU_WINDOW, len(team))} "
                  f"episodes) [{t_train:.1f}s, {t_train / o['episodes']:.2f}s/ep]", flush=True)
            if o.get("train_only"):   # validation and test later with --eval-only
                meta.update({"status": "trained", "end_time_training": now_str(),
                             "note": "trained with --train-only; validation + TEST by --eval-only"})
                write_json(os.path.join(run_dir, "run_meta.json"), meta)
                return
        coordinated = o["version"] == "coordinated"
        ext = "pkl" if o["algo"] == "tabular" else "pt"
        names = sorted(os.listdir(os.path.join(run_dir, "checkpoints")), key=lambda n: int(n.split("_")[1].split(".")[0]))
        if o.get("eval_only") and o.get("checkpoints"):   # validate only these checkpoints (one worker's share)
            names = [n for n in names if n.split(".")[0] in o["checkpoints"]]
            if len(names) != len(o["checkpoints"]):
                raise SystemExit(f"unknown checkpoints in {o['checkpoints']}")
        scores = []
        for name in names:
            per = {}
            model = None if o.get("select_test") else load_model(o["algo"], os.path.join(run_dir, "checkpoints", name),
                                                                 env.obs_dim, hp, env.n_actions)
            for v in o["val_seeds"]:
                d = os.path.join(run_dir, "validation", name.split(".")[0], f"val_seed{v}")
                if o.get("select_test"):   # validated earlier by --eval-only --checkpoints
                    if not os.path.isfile(os.path.join(d, "eval_summary.json")):
                        raise SystemExit(f"{d}: not validated yet (run --eval-only --checkpoints first)")
                    per[str(v)] = json.load(open(os.path.join(d, "eval_summary.json")))["mean_team_reward"]
                    continue
                sv = evaluate(make_env, greedy_policy(o["algo"], model, coordinated), v, o["val_episodes"], d,
                              {"label": "VALIDATION (checkpoint choice only)", "checkpoint": name}, write_steps=False)
                per[str(v)] = sv["mean_team_reward"]
                rw.step(f"{o['algo']}/{o['version']} seed {seed}: validation {name.split('.')[0]}")
            score = float(np.mean(list(per.values())))   # equal episodes per seed -> the mean over all episodes
            scores.append({"checkpoint": name.split(".")[0], "mean_team_reward": score, "per_validation_seed": per})
            print(f"[{o['algo']}/{o['version']} seed {seed}] validation {name.split('.')[0]}: team {score:.2f}", flush=True)
        if o.get("eval_only") and o.get("checkpoints"):
            meta = json.load(open(os.path.join(run_dir, "run_meta.json")))   # re-read: other workers validate the same run
            meta.update({"status": "evaluating", "validated_checkpoints": sorted(set(meta.get("validated_checkpoints", []))
                                                                                 | set(o["checkpoints"]))})
            write_json(os.path.join(run_dir, "run_meta.json"), meta)
            return
        best = max(scores, key=lambda x: (x["mean_team_reward"], int(x["checkpoint"].split("_")[1])))
        shutil.copy(os.path.join(run_dir, "checkpoints", f"{best['checkpoint']}.{ext}"), os.path.join(run_dir, f"selected.{ext}"))
        write_json(os.path.join(run_dir, "selection.json"),
                   {"rule": "highest mean team reward on the validation episodes; ties -> the later checkpoint",
                    "validation_seeds": o["val_seeds"], "validation_episodes_per_seed": o["val_episodes"],
                    "selected_checkpoint": best["checkpoint"], "scores": scores})
        model = load_model(o["algo"], os.path.join(run_dir, f"selected.{ext}"), env.obs_dim, hp, env.n_actions)
        tests = {}
        for t in o["test_seeds"]:
            tests[t] = evaluate(make_env, greedy_policy(o["algo"], model, coordinated), t, o["test_episodes"],
                                os.path.join(run_dir, f"test_heldout_seed{t}"),
                                {"label": f"TEST (held-out seed) · {meta['label']}", "algo": o["algo"], "version": o["version"],
                                 "model": "selected", "checkpoint": best["checkpoint"], **meta_of(env)})
            rw.step(f"{o['algo']}/{o['version']} seed {seed}: TEST seed {t}")
        meta.update({"status": "complete", "end_time": now_str(), "selected_checkpoint": best["checkpoint"],
                     **({"evaluation_seconds": round(time.time() - t0, 1)} if o.get("eval_only")
                        else {"wall_clock_seconds": round(time.time() - t0, 1)})})
        write_json(os.path.join(run_dir, "run_meta.json"), meta)
        append_csv_row(runs_log(o), {
            "end_time": meta["end_time"], "run_type": o["run_type"], "env_version": meta["env_version"], "algo": o["algo_dir"],
            "version": o["version"], "cells": o["cells"], "ues": o["ues"], "seed": seed, "episodes": meta["episodes"],
            "sim_seed_first": meta["episode_sim_seed_first"], "sim_seed_last": meta["episode_sim_seed_last"],
            "plateau_window": meta["plateau_window_episodes"],
            "plateau_mean_team": round(meta["plateau_mean_team_reward"], 4), "plateau_std_team": round(meta["plateau_std_team_reward"], 4),
            "selected_checkpoint": best["checkpoint"], "validation_score": round(best["mean_team_reward"], 4),
            **{f"test_team_seed{t}": round(ts["mean_team_reward"], 4) for t, ts in tests.items()},
            "wall_clock_seconds": meta.get("wall_clock_seconds", meta.get("evaluation_seconds")),
            "seconds_per_training_episode": meta["seconds_per_training_episode"],
            "gui_max_gap_s": meta["gui_max_gap_between_ticks_s"], "git_commit": meta.get("git_commit"), "git_dirty": meta.get("git_dirty"),
            "hyperparameters": json.dumps(meta["hyperparameters"], default=list)})
        for t, ts in tests.items():
            print(f"[{o['algo']}/{o['version']} seed {seed}] TEST seed {t} x {o['test_episodes']}: team "
                  f"{ts['mean_team_reward']:.2f}  energy {ts['energy_total']:.1f}  dropped {100 * ts['dropped_share_total']:.2f}%  "
                  f"SINR {ts['sinr_mean_db']:.1f} dB (p5 {ts['sinr_p5_db']:.1f})  Jain {ts['jain']:.3f}  "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    except BaseException as e:   # record the failure in run_meta, then re-raise
        meta.update(status="failed", end_time=now_str(), error=repr(e), traceback=traceback.format_exc())
        write_json(os.path.join(run_dir, "run_meta.json"), meta)
        raise
    finally:
        env.close()


def main(argv):
    o = parse(argv)
    import torch
    torch.set_num_threads(o["torch_threads"])
    check_one_run_at_a_time(o["port"])
    n_ckpt = len(range(o["checkpoint_every"], o["episodes"] + 1, o["checkpoint_every"]))
    units = len(o["seeds"]) * (o["episodes"] + n_ckpt * len(o["val_seeds"]) + len(o["test_seeds"]))
    out_root = cells_dir(o)
    t0 = time.time()
    with RunProgress(f"{o['run_type']} run — {o['algo']} / {o['version']} — {o['cells']} cells x {o['ues']} users", units) as rw:
        tick = TickTracker(rw.tick)
        for seed in o["seeds"]:   # one algorithm and version per command; its seeds one after another
            run_one(o, seed, rw, tick)
    print(f"[{o['algo']}/{o['version']}] seeds {o['seeds']} done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main(sys.argv[1:])
