"""
marl_baselines.py
-----------------
The always-on baseline: every cell stays Active for the whole episode (no sleep, no load-balancing offset). It is
played on exactly the same traffic as the learners, so the learners can be compared with it episode by episode.

    python stage2/marl_baselines.py --test     --variant=S5pos --reward-mult=2 --reward-offset=1.2   # TEST seeds 100-102 x 50
    python stage2/marl_baselines.py --training --variant=S5pos --reward-mult=2 --reward-offset=1.2   # training seeds 0-2 x 1,000

--test      the 150 test episodes (seeds 100, 101, 102; 50 episodes each), the reference of the test results.
--training  the training traffic of seeds 0, 1, 2 (1,000 episodes each), the reference of the training figures
            (energy and energy efficiency as a percentage of always-on on the same training episode).
Options: --cells (5) --ues (50) --port (5555) --variant (the folder name: baselines_<variant>) --test-seeds --seeds,
the reward settings of stage2/marl_train.py (--wP --wD --wS --wLb --sinr-threshold --assoc-sinr) and the positive
reward transform (--reward-mult --reward-offset). The defaults of the reward weights are in stage2/config_option1.json.
Output (refuses to overwrite): results/full/<environment version>/baselines_<variant>/cells<N>_ue<U>/
test_seed<t>/always_active/ and train_seed<k>/always_active/ (episode_metrics.csv, eval_summary.json).
"""

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from stage2.utils import check_one_run_at_a_time, TickTracker, RunProgress
from stage2.multicell_env import MultiCellEnv, ENV_VERSION
from stage2.marl_lib import RESULTS, evaluate, env_meta
from stage2.marl_train import WEIGHT_FLAGS

TEST_SEEDS, TRAINING_SEEDS = [100, 101, 102], [0, 1, 2]


def always_active(obs):
    return np.zeros(len(obs), dtype=np.float32)   # action 0 = Active (with the 0 dB offset)


def parse(argv):
    o = {"mode": None, "cells": 5, "ues": 50, "port": 5555, "variant": None, "test_seeds": list(TEST_SEEDS),
         "seeds": list(TRAINING_SEEDS), "test_episodes": 50, "training_episodes": 1000}
    for a in argv:
        k, _, v = a.lstrip("-").partition("=")
        k = k.replace("-", "_")
        if k in ("test", "training"):
            o["mode"] = k
        elif k in ("no_gui", "no_keep_awake"):   # accepted for older commands
            pass
        elif k in ("cells", "ues", "port", "test_episodes", "training_episodes"):
            o[k] = int(v)
        elif k == "variant":
            o[k] = v
        elif k in ("reward_mult", "reward_offset"):
            o[k] = float(v)
        elif k.lower() in WEIGHT_FLAGS:
            o.setdefault("weights", {})[WEIGHT_FLAGS[k.lower()]] = float(v)
        elif k in ("test_seeds", "seeds"):
            o[k] = [int(x) for x in v.split(",") if x.strip()]
        else:
            raise SystemExit(__doc__)
    if o["mode"] is None:
        raise SystemExit(__doc__)
    if any(t not in TEST_SEEDS for t in o["test_seeds"]) or any(s not in TRAINING_SEEDS for s in o["seeds"]):
        raise SystemExit("test seeds must be from 100-102 and training seeds from 0-2")
    if (o.get("weights") or "reward_mult" in o or "reward_offset" in o) and not o.get("variant"):
        raise SystemExit("reward settings need --variant=<name> (the folder baselines_<name>/; nothing is overwritten)")
    return o


def main(argv):
    o = parse(argv)
    bdir = "baselines" + (f"_{o['variant']}" if o.get("variant") else "")
    out = os.path.join(RESULTS, "full", ENV_VERSION, bdir, f"cells{o['cells']}_ue{o['ues']}")
    check_one_run_at_a_time(o["port"])
    jobs = ([(t, f"test_seed{t}", o["test_episodes"], "BASELINE always-on on TEST") for t in o["test_seeds"]] if o["mode"] == "test" else
            [(s, f"train_seed{s}", o["training_episodes"], "BASELINE always-on on TRAINING traffic") for s in o["seeds"]])
    with RunProgress(f"always-on baseline, {o['mode']} — {o['cells']} cells x {o['ues']} users", len(jobs), every=1) as rw:
        tick = TickTracker(rw.tick)

        def make_env(seed_fn):
            return MultiCellEnv(n_cells=o["cells"], n_ue=o["ues"], version="alone", episode_seed_fn=seed_fn, port=o["port"],
                                tick_fn=tick, reward_mult=o.get("reward_mult", 1.0), reward_offset=o.get("reward_offset", 0.0),
                                weights={"action": "sw", **o.get("weights", {})})

        for seed, folder, n_eps, label in jobs:
            d = os.path.join(out, folder, "always_active")
            if os.path.exists(os.path.join(d, "eval_summary.json")):
                print(f"[{folder}] already done, kept")
                rw.step(folder)
                continue
            s = evaluate(make_env, always_active, seed, n_eps, d,
                         {"label": label, "policy": "always_active", **env_meta(make_env(lambda i: 1))},
                         write_steps=False)
            print(f"[{folder}] always-on: team {s['mean_team_reward']:.2f}  energy {s['energy_total']:.1f}  "
                  f"dropped {100 * s['dropped_share_total']:.2f}%  SINR {s['sinr_mean_db']:.1f} dB  Jain {s['jain']:.3f}", flush=True)
            rw.step(folder)


if __name__ == "__main__":
    main(sys.argv[1:])
