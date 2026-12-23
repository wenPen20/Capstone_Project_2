"""
stage2_stats.py
---------------
Statistics of the final runs on the test episodes (read-only).

    python stage2/stage2_stats.py --set=S5pos      # sleep-wake with load balancing (+ sleep-wake only, Double DQN and PPO)
    python stage2/stage2_stats.py --set=S5pos_sw   # sleep-wake only, all three algorithms
    [--cells=5] [--ues=50] [--out=<folder>]

Policies: every trained algorithm x version of the set found under results/full/<environment version>/<algo>/<version>/
cells<N>_ue<U>/seed{0,1,2}/ (the selected models on test seeds 100-102 x 50 = 150 episodes), averaged over the three
models per episode, plus always-on on the same 150 episodes.

1. Paired comparisons: for each learner against every other policy, the per-episode difference in team reward
   (learner minus the other), its 95% percentile bootstrap CI (10,000 resamples of episodes, seed 20261018, one
   resample matrix shared by every pair and measure) and the two-sided Wilcoxon signed-rank test. Verdict: "better" =
   CI entirely above 0 and difference >= 2 points per episode; "worse" = CI entirely below 0 and <= -2; otherwise
   "tie". Next to it, as totals over the same episodes: energy saving (pp vs always-on), data lost (pp) and mean SINR
   (dB; episodes where both serve a user).
2. Per-seed totals (team reward, energy % of always-on, data lost, SINR) for every learner.
3. Overall comparison over the policy means: energy saving (higher), EE = served / energy (higher), data lost
   (lower), mean SINR (higher), 5th-percentile SINR (higher), Jain index of awake cells (higher), switches per episode
   (lower); the non-dominated policies for (energy saving, data lost, mean SINR) and each 2-D pair; average rank and
   the min-max normalised average over the seven measures (equal weights).
Output (CSV and JSON; refuses to overwrite): results/full/<environment version>/stats_cells<N>_ue<U>_<set>/ (or --out).
Everything is on the test episodes (held-out seeds 100-102).
"""

import csv
import itertools
import json
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from stage2.utils import (wilcoxon_signed_rank, percentile_ci, BOOTSTRAP_SEED, BOOTSTRAP_RESAMPLES, MIN_DIFF,
                                     self_test)
from stage2.utils import git_info, now_str
from stage2.marl_lib import RESULTS
from stage2.multicell_env import ENV_VERSION

ENV = ENV_VERSION
# The result sets of the report (--set): S5pos = sleep-wake with load balancing (coordinated and acting alone) and
# sleep-wake only for Double DQN and PPO; S5pos_sw = sleep-wake only, coordinated, all three algorithms.
SETS = {"S5pos": {"algos": {"double_dqn_S5pos_swlb": "Double DQN SW+LB", "ppo_std_S5pos_swlb": "PPO SW+LB",
                            "tabular_T2_S5pos_swlb": "Tabular Q (T2) SW+LB", "double_dqn_S5pos": "Double DQN SW only",
                            "ppo_std_S5pos": "PPO SW only"},
                  "baselines": "baselines_S5pos"},
        "S5pos_sw": {"algos": {"double_dqn_S5pos": "Double DQN SW only", "ppo_std_S5pos": "PPO SW only",
                               "tabular_T2_S5pos": "Tabular Q (T2) SW only"},
                     "baselines": "baselines_S5pos"}}
ALGOS = dict(SETS["S5pos"]["algos"])
BASE_DIR = "baselines_S5pos"
VERSIONS = {"coordinated": "coordinated", "alone_shared": "acting alone (shared)"}
BASELINES = {"always_active": "Always Active"}
TEST_SEEDS, SEEDS = [100, 101, 102], [0, 1, 2]
MEASURES = [("energy_saving", True), ("ee", True), ("data_lost", False), ("sinr_mean", True), ("sinr_p5", True),
            ("jain", True), ("switches", False)]
HIGHER = dict(MEASURES)
PARETO_3D = ["energy_saving", "data_lost", "sinr_mean"]
PAIRS_2D = [("energy_saving", "data_lost"), ("energy_saving", "sinr_mean"), ("ee", "data_lost")]


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def arr(rows, k):
    return np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows])


KEYS = ("team_reward", "energy", "served", "arrivals", "dropped", "sinr_mean_db", "sinr_p5_db", "jain", "switches")


def load(folder_of_seed):
    """{key: per-episode array over TEST 100-102 x 50}, checking the episodes are the same everywhere."""
    out = {k: [] for k in KEYS}
    sims = []
    for t in TEST_SEEDS:
        rows = read(os.path.join(folder_of_seed(t), "episode_metrics.csv"))
        if len(rows) != 50:
            raise SystemExit(f"{folder_of_seed(t)}: {len(rows)} episodes, expected 50")
        sims += [int(r["sim_seed"]) for r in rows]
        for k in KEYS:
            out[k] += list(arr(rows, k))
    return {k: np.array(v) for k, v in out.items()}, sims


def collect(cells, ues):
    tag = f"cells{cells}_ue{ues}"
    root = os.path.join(RESULTS, "full", ENV)
    policies, sims_ref, per_seed = {}, None, []
    for b, name in BASELINES.items():
        d, sims = load(lambda t, b=b: os.path.join(root, BASE_DIR, tag, f"test_seed{t}", b))
        policies[b] = {"name": name, "kind": "baseline", **d}
        sims_ref = sims_ref or sims
        if sims != sims_ref:
            raise SystemExit(f"{b}: TEST episodes differ")
    for a, v in itertools.product(ALGOS, VERSIONS):
        dirs = [os.path.join(root, a, v, tag, f"seed{s}") for s in SEEDS]
        if not all(os.path.exists(os.path.join(d, f"test_heldout_seed{t}", "episode_metrics.csv")) for d in dirs for t in TEST_SEEDS):
            continue
        seeds = []
        for s, d in zip(SEEDS, dirs):
            x, sims = load(lambda t, d=d: os.path.join(d, f"test_heldout_seed{t}"))
            if sims != sims_ref:
                raise SystemExit(f"{a}/{v} seed {s}: TEST episodes differ from the baselines'")
            seeds.append(x)
            per_seed.append((a, v, s, x))
        with np.errstate(all="ignore"):
            mean = {k: (np.nanmean(np.stack([x[k] for x in seeds]), axis=0) if k.startswith("sinr")
                        else np.mean(np.stack([x[k] for x in seeds]), axis=0)) for k in KEYS}
        policies[f"{a}/{v}"] = {"name": f"{ALGOS[a]} ({VERSIONS[v]})", "kind": "learner", "algo": a, "version": v, **mean}
    return policies, per_seed


def totals(p, on):
    e_on = on["energy"].sum()
    with np.errstate(all="ignore"):
        return {"team_reward": float(np.mean(p["team_reward"])),
                "energy_pct_of_always_on": float(100 * p["energy"].sum() / e_on),
                "energy_saving": float(100 * (1 - p["energy"].sum() / e_on)),
                "ee": float(p["served"].sum() / p["energy"].sum()),
                "data_lost": float(100 * p["dropped"].sum() / p["arrivals"].sum()),
                "sinr_mean": float(np.nanmean(p["sinr_mean_db"])), "sinr_p5": float(np.nanmean(p["sinr_p5_db"])),
                "jain": float(np.mean(p["jain"])), "switches": float(np.mean(p["switches"]))}


def verdict(mean, lo, hi):
    if lo > 0 and mean >= MIN_DIFF:
        return "better"
    if hi < 0 and mean <= -MIN_DIFF:
        return "worse"
    return "tie"


def paired(policies, boot_idx):
    on = policies["always_active"]
    rows = []
    for ref_key, ref in policies.items():
        if ref["kind"] != "learner":
            continue
        for key, x in policies.items():
            if key == ref_key:
                continue
            d = ref["team_reward"] - x["team_reward"]
            boot = d[boot_idx].mean(axis=1)
            lo, hi = percentile_ci(boot)
            _, n_nz, p = wilcoxon_signed_rank(d)
            e_on = on["energy"]
            d_save = x["energy"] - ref["energy"]
            save_boot = 100 * d_save[boot_idx].sum(axis=1) / e_on[boot_idx].sum(axis=1)
            arrivals = ref["arrivals"]
            d_lost = ref["dropped"] - x["dropped"]
            lost_boot = 100 * d_lost[boot_idx].sum(axis=1) / arrivals[boot_idx].sum(axis=1)
            ds = ref["sinr_mean_db"] - x["sinr_mean_db"]
            ok = np.isfinite(ds)
            s_lo, s_hi = (percentile_ci(np.nanmean(np.where(ok, ds, np.nan)[boot_idx], axis=1)) if ok.any()
                          else (float("nan"), float("nan")))
            rows.append({"policy": ref["name"], "vs": x["name"], "n_episodes": int(len(d)),
                         "team_diff": float(d.mean()), "team_ci_low": lo, "team_ci_high": hi, "wilcoxon_p": p,
                         "wilcoxon_n_nonzero": n_nz, "verdict": verdict(float(d.mean()), lo, hi),
                         "energy_saving_diff_pp": float(100 * d_save.sum() / e_on.sum()),
                         "energy_saving_ci": list(percentile_ci(save_boot)),
                         "data_lost_diff_pp": float(100 * d_lost.sum() / arrivals.sum()),
                         "data_lost_ci": list(percentile_ci(lost_boot)),
                         "sinr_diff_db": float(np.nanmean(ds)) if ok.any() else float("nan"),
                         "sinr_ci": [s_lo, s_hi], "sinr_episodes_compared": int(ok.sum())})
    return rows


def dominated(p, others, keys):
    ge = lambda a, b, k: a[k] >= b[k] if HIGHER[k] else a[k] <= b[k]
    gt = lambda a, b, k: a[k] > b[k] if HIGHER[k] else a[k] < b[k]
    return any(all(ge(o, p, k) for k in keys) and any(gt(o, p, k) for k in keys) for o in others if o is not p)


def scores(rows):
    for name, higher in MEASURES:
        vals = [r[name] for r in rows]
        order = sorted(vals, reverse=higher)
        lo, hi = min(vals), max(vals)
        for r in rows:
            r[f"rank_{name}"] = order.index(r[name]) + 1 + (order.count(r[name]) - 1) / 2
            x = (r[name] - lo) / (hi - lo) if hi > lo else 1.0
            r[f"norm_{name}"] = x if higher else 1 - x
    for r in rows:
        r["average_rank"] = float(np.mean([r[f"rank_{n}"] for n, _ in MEASURES]))
        r["normalised_score"] = float(np.mean([r[f"norm_{n}"] for n, _ in MEASURES]))


def write_csv(path, rows):
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main(argv):
    global ENV, ALGOS, BASE_DIR
    o = {"cells": 5, "ues": 50, "out": None, "env": ENV, "set": "S5pos"}
    for a in argv:
        k, _, v = a.lstrip("-").partition("=")
        o[k] = v if k in ("out", "env", "set") else int(v)
    ENV = o["env"]
    if o["set"]:
        ALGOS, BASE_DIR = dict(SETS[o["set"]]["algos"]), SETS[o["set"]]["baselines"]
    tag = f"cells{o['cells']}_ue{o['ues']}"
    out = o["out"] or os.path.join(RESULTS, "full", ENV, f"stats_{tag}" + (f"_{o['set']}" if o["set"] else ""))
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; refusing to overwrite.")
    worst = self_test()
    policies, per_seed = collect(o["cells"], o["ues"])
    n = len(policies["always_active"]["team_reward"])
    boot_idx = np.random.default_rng(BOOTSTRAP_SEED).integers(0, n, size=(BOOTSTRAP_RESAMPLES, n))
    pairs = paired(policies, boot_idx)
    on = policies["always_active"]
    pareto_rows = []
    for key, p in policies.items():
        pareto_rows.append({"policy": p["name"], "key": key, "kind": p["kind"], "algo": p.get("algo"),
                            "version": p.get("version"), **totals(p, on)})
    mark = lambda keys, tagname: [r.__setitem__(tagname, not dominated(r, pareto_rows, keys)) for r in pareto_rows]
    mark(PARETO_3D, "on_frontier_3d")
    for xk, yk in PAIRS_2D:
        mark([xk, yk], f"on_frontier_{xk}_vs_{yk}")
    scores(pareto_rows)
    seed_rows = []
    for a, v, s, x in per_seed:
        t = totals(x, on)
        seed_rows.append({"policy": f"{ALGOS[a]} ({VERSIONS[v]})", "trained_seed": s, **t})
    os.makedirs(out)
    write_csv(os.path.join(out, f"pairs_{tag}.csv"), pairs)
    write_csv(os.path.join(out, f"policies_{tag}.csv"), pareto_rows)
    write_csv(os.path.join(out, f"per_seed_{tag}.csv"), seed_rows)
    with open(os.path.join(out, "stats_summary.json"), "w") as f:
        json.dump({"label": "TEST (held-out seeds 100-102; statistics only)", "env": ENV, "cells": o["cells"], "ues": o["ues"],
                   "set": o["set"], "baselines": BASE_DIR,
                   "policies": list(policies), "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED},
                   "wilcoxon_self_test_max_abs_p_diff": worst, "verdict_rule": f"better: CI > 0 and diff >= {MIN_DIFF}; "
                   f"worse: CI < 0 and diff <= -{MIN_DIFF}; else tie (team reward per episode)",
                   "pareto_3d": PARETO_3D, "score_measures": [m for m, _ in MEASURES],
                   "frontier_3d": [r["policy"] for r in pareto_rows if r["on_frontier_3d"]],
                   "by_normalised_score": [(r["policy"], round(r["normalised_score"], 3)) for r in
                                           sorted(pareto_rows, key=lambda r: -r["normalised_score"])],
                   "by_average_rank": [(r["policy"], round(r["average_rank"], 2)) for r in
                                       sorted(pareto_rows, key=lambda r: r["average_rank"])],
                   "created": now_str(), **git_info()}, f, indent=2, default=float)
    for r in pairs:
        print(f"{r['policy']:34} vs {r['vs']:34} team {r['team_diff']:+7.2f} [{r['team_ci_low']:+7.2f}, {r['team_ci_high']:+7.2f}] "
              f"{r['verdict']:6} | lost {r['data_lost_diff_pp']:+5.2f} pp | saving {r['energy_saving_diff_pp']:+6.2f} pp | "
              f"SINR {r['sinr_diff_db']:+5.2f} dB")
    print("frontier (3-D):", [r["policy"] for r in pareto_rows if r["on_frontier_3d"]])
    print("normalised score:", [(r["policy"], round(r["normalised_score"], 3)) for r in sorted(pareto_rows, key=lambda r: -r["normalised_score"])])
    print(f"Written: {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
