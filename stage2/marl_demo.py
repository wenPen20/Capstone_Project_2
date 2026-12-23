"""
marl_demo.py
------------
Demo of the final system: five small cells with 50 users, one agent per cell choosing a sleep level and a
load-balancing offset (12 joint actions), with the trained coordinated models (sleep-wake with load balancing).
It plays one test episode with the chosen algorithm, plays always-on on exactly the same traffic, prints a short
live table and a summary, and saves one figure. It needs no display window.

    python stage2/marl_demo.py                      # PPO, test episode 1
    python stage2/marl_demo.py --algo=all           # PPO, Double DQN and Tabular Q-learning, one after another
    python stage2/marl_demo.py --algo=double_dqn --episode=7

Options: --algo=ppo (default) | double_dqn | tabular | all; --episode=1..50 (test seed 100); --seed=0|1|2 (which of
the three trained models); --every=20 (rows of the live table: one per this many steps); --port=5555;
--out=demo_output (where the figure goes).
The settings (reward weights, offsets, hyperparameters) are read from the model's run_meta.json, so the demo runs
exactly as the final runs did. At the end it checks the episode against the saved test result of the same model.
"""

import csv
import json
import os
import sys
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from stage2 import marl_train
from stage2.marl_lib import RESULTS, episode_seed, play_episode
from stage2.marl_baselines import always_active
from stage2.multicell_env import MultiCellEnv, ENV_VERSION
from stage2.utils import check_one_run_at_a_time

TEST_SEED = 100
FOLDER = {"ppo": ("ppo_std", "ppo_std_S5pos_swlb", "PPO"), "double_dqn": ("double_dqn", "double_dqn_S5pos_swlb", "Double DQN"),
          "tabular": ("tabular", "tabular_T2_S5pos_swlb", "Tabular Q-learning")}
LEVELS = ["Active", "SM1", "SM2", "SM3"]


def parse(argv):
    o = {"algo": "ppo", "episode": 1, "seed": 0, "every": 20, "port": 5555, "out": "demo_output"}
    for a in argv:
        k, _, v = a.lstrip("-").partition("=")
        if k not in o:
            raise SystemExit(__doc__)
        o[k] = v if k in ("algo", "out") else int(v)
    if o["algo"] not in list(FOLDER) + ["all"]:
        raise SystemExit("--algo must be ppo, double_dqn, tabular or all")
    if not 1 <= o["episode"] <= 50 or o["seed"] not in (0, 1, 2):
        raise SystemExit("--episode must be 1..50 and --seed 0, 1 or 2")
    return o


def run_dir(name, seed):
    return os.path.join(RESULTS, "full", ENV_VERSION, FOLDER[name][1], "coordinated", "cells5_ue50", f"seed{seed}")


def saved_row(path, episode):
    rows = list(csv.DictReader(open(path)))
    return rows[episode - 1]


def measures(row, on):
    """The summary numbers of one episode; energy saved is relative to always-on on the same episode."""
    return {"energy saved (%)": 100 * (1 - float(row["energy"]) / float(on["energy"])) if on is not None else 0.0,
            "data lost (%)": 100 * float(row["dropped"]) / float(row["arrivals"]),
            "average SINR (dB)": float(row["sinr_mean_db"]),
            "Jain's index": float(row["jain"]),
            "team reward": float(row["team_reward"]),
            "sleep-level changes": float(row["switches"])}


def play(name, o):
    algo, folder, title = FOLDER[name]
    d = run_dir(name, o["seed"])
    meta = json.load(open(os.path.join(d, "run_meta.json")))
    hp = meta["hyperparameters"]
    if algo == "tabular":
        marl_train.TAB["bins"] = hp["state_bins"]   # the state binning the table was trained with
    env = MultiCellEnv(n_cells=meta["n_cells"], n_ue=meta["n_ue"], version=meta["version"],
                       episode_seed_fn=lambda i: episode_seed(TEST_SEED, o["episode"] - 1 + i), port=o["port"],
                       reward_mult=meta["reward_transform"]["mult"], reward_offset=meta["reward_transform"]["offset"],
                       weights=dict(meta["reward_weights"]))
    model = marl_train.load_model(algo, os.path.join(d, "selected.pkl" if algo == "tabular" else "selected.pt"), env.obs_dim, hp,
                                  n_actions=env.n_actions)
    policy = marl_train.greedy_policy(algo, model, meta["version"] == "coordinated")
    trace = {"load": [], "tier": [], "off": []}
    n = meta["n_cells"]
    print(f"\n=== {title} (trained model {o['seed']}), test episode {o['episode']} — {n} cells, {meta['n_ue']} users ===")
    print("step  " + "  ".join(f"C{c + 1}: load level  offset" for c in range(n)))

    def on_step(obs, a, rewards, obs2, info):
        trace["load"].append(np.asarray(info["load"], dtype=float))
        trace["tier"].append(np.asarray(info["tier"], dtype=int))
        trace["off"].append(np.asarray(info["off"], dtype=float))
        t = len(trace["tier"])
        if t == 1 or t % o["every"] == 0:
            print(f"{t:4d}  " + "  ".join(f"    {info['load'][c]:4.2f} {LEVELS[int(info['tier'][c])]:6s} {info['off'][c]:+3.0f} dB"
                                          for c in range(n)), flush=True)

    t0 = time.time()
    try:
        stats, _ = play_episode(env, policy, on_step)
        row = stats.summary(o["episode"], env.current_sim_seed, 0)
    finally:
        env.close()
    # always-on on the same traffic (as the always-on baseline: sleep-only action set, all cells Active, no offset)
    on_env = MultiCellEnv(n_cells=meta["n_cells"], n_ue=meta["n_ue"], version="alone",
                          episode_seed_fn=lambda i: episode_seed(TEST_SEED, o["episode"] - 1 + i), port=o["port"],
                          reward_mult=meta["reward_transform"]["mult"], reward_offset=meta["reward_transform"]["offset"],
                          weights={**meta["reward_weights"], "action": "sw"})
    try:
        on_stats, _ = play_episode(on_env, always_active)
        on_row = on_stats.summary(o["episode"], on_env.current_sim_seed, 0)
    finally:
        on_env.close()
    print(f"(both episodes played in {time.time() - t0:.0f} s)")
    return title, meta, row, on_row, trace


def report(title, o, row, on_row):
    a, b = measures(row, on_row), measures(on_row, on_row)
    print(f"\nSummary — {title} vs always-on, test episode {o['episode']}")
    print(f"  {'':22s} {title:>20s} {'always-on':>12s}")
    for k in a:
        print(f"  {k:22s} {a[k]:20.2f} {b[k]:12.2f}")
    print("  Note: this is one test episode. The report's results are averages over 150 test episodes, so these numbers differ from them.")
    # the check: the same model on the same episode must give exactly the saved test result
    d = run_dir(o["algo_now"], o["seed"])
    saved = saved_row(os.path.join(d, f"test_heldout_seed{TEST_SEED}", "episode_metrics.csv"), o["episode"])
    saved_on = saved_row(os.path.join(RESULTS, "full", ENV_VERSION, "baselines_S5pos", "cells5_ue50", f"test_seed{TEST_SEED}",
                                      "always_active", "episode_metrics.csv"), o["episode"])
    keys = ("team_reward", "energy", "served", "arrivals", "dropped", "switches")
    diff = max(abs(float(row[k]) - float(saved[k])) for k in keys)
    diff_on = max(abs(float(on_row[k]) - float(saved_on[k])) for k in keys)
    ok = diff <= 1e-6 and diff_on <= 1e-6
    print(f"  Check against the saved test results of this model and of always-on: {'identical' if ok else 'DIFFERENT'} "
          f"(largest differences {diff:.2g} and {diff_on:.2g})")
    return ok


def figure(title, o, trace):
    import matplotlib
    matplotlib.use("Agg")   # no display window needed
    import matplotlib.pyplot as plt
    load, tier, off = (np.array(trace[k]) for k in ("load", "tier", "off"))
    t = np.arange(1, len(tier) + 1) * 0.1   # 0.1 s per step
    colours = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for c in range(load.shape[1]):
        col = colours[c % len(colours)]
        axes[0].plot(t, load[:, c], color=col, linewidth=1.4, label=f"C{c + 1}")
        axes[1].step(t, tier[:, c] + (c - 2) * 0.06, where="post", color=col, linewidth=1.4)
        axes[2].step(t, off[:, c] + (c - 2) * 0.3, where="post", color=col, linewidth=1.4)
    axes[0].set_ylabel("Traffic (area load)")
    axes[0].set_ylim(0, 1.05)
    axes[1].set_yticks(range(4), LEVELS)
    axes[1].invert_yaxis()
    axes[1].set_ylabel("Sleep level")
    axes[2].set_yticks([-6, 0, 6], ["−6 dB", "0 dB", "+6 dB"])
    axes[2].set_ylabel("Load-balancing offset")
    axes[2].set_xlabel("Time (s)")
    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(ncol=5, fontsize=9, loc="upper right", frameon=False)
    fig.suptitle(f"{title}: one test episode ({o['episode']}) — traffic, sleep levels and offsets per cell", fontsize=12.5,
                 fontweight="bold", x=0.01, ha="left")
    fig.text(0.01, 0.01, "Lines are offset slightly so that cells on the same level stay visible.", fontsize=8.5, color="#52514e")
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    os.makedirs(o["out"], exist_ok=True)
    path = os.path.join(o["out"], f"demo_{o['algo_now']}_episode{o['episode']}.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"  Figure saved: {path}")


def main(argv):
    o = parse(argv)
    check_one_run_at_a_time(o["port"])
    names = list(FOLDER) if o["algo"] == "all" else [o["algo"]]
    all_ok = True
    for name in names:
        o["algo_now"] = name
        title, meta, row, on_row, trace = play(name, o)
        all_ok &= report(title, o, row, on_row)
        figure(title, o, trace)
    print("\nDemo finished." + ("" if all_ok else " Warning: a result differed from the saved test result."))


if __name__ == "__main__":
    main(sys.argv[1:])
