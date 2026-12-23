"""
report_figures.py
-----------------
Draws Figures 4.1 to 4.33 of the final report from the saved result files. No training or simulation is run.

    python report_figures.py --results <folder with the final result sets> --out <output folder>

The results folder holds one folder per algorithm and version (for example ppo_std_S5pos and ppo_std_S5pos_swlb) and
the always-on results (baselines_S5pos). Files read: episode_metrics.csv (training and test) and selection.json.
SW = sleep-wake only, LB = load balancing.
"""

import argparse
import csv
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser(description="Draw the report figures from the saved results")
p.add_argument("--results", required=True)
p.add_argument("--out", default="figures")
args = p.parse_args()
R = args.results
OUT = args.out
os.makedirs(OUT, exist_ok=True)
# output name -> figure number in the report
FIGURE = {
    "T11_train_sw_team": 1,
    "T12_train_sw_ec": 2,
    "T13_train_sw_ee": 3,
    "T14_train_sw_jain": 4,
    "T15_train_sw_depth": 5,
    "T21_train_swlb_team": 6,
    "T22_train_swlb_ec": 7,
    "T23_train_swlb_ee": 8,
    "T24_train_swlb_jain": 9,
    "T25_train_swlb_depth": 10,
    "R11_test_sw_ec": 11,
    "R12_test_sw_lost": 12,
    "R13_test_sw_gain": 13,
    "R14_test_sw_ee": 14,
    "R15_test_sw_sinr": 15,
    "R21_test_swlb_ec": 16,
    "R22_test_swlb_lost": 17,
    "R23_test_swlb_gain": 18,
    "R24_test_swlb_ee": 19,
    "R25_test_swlb_sinr": 20,
    "R26_test_swlb_jain": 21,
    "R27_test_swlb_depth": 22,
    "L1_effect_saved": 23,
    "L2_effect_lost": 24,
    "L3_effect_jain": 25,
    "T31_train_ppo_sw_vs_swlb": 26,
    "L4_ppo_gain": 27,
    "L5_ppo_lost": 28,
    "B1_breakdown_sw": 29,
    "B2_breakdown_swlb": 30,
    "V1_validation_ppo_std": 31,
    "V2_validation_double_dqn": 32,
    "V3_validation_tabular_T2": 33,
}


def out_path(name):
    return f"{OUT}/Figure_4.{FIGURE[name]:02d}.png"


T = "cells5_ue50"
AL = [("double_dqn", "Double DQN", "#2a78d6"), ("ppo_std", "PPO", "#8a3fc9"), ("tabular_T2", "Tabular Q", "#1baf7a")]
GREY = "#898781"
MUT = "#52514e"
VV = {"sw": ("S5pos", "SW only"), "swlb": ("S5pos_swlb", "SW + LB")}


def g1(y, s):
    r = int(4 * s + 0.5)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(np.asarray(y, float), r, mode="symmetric"), k, "valid")


def rd(p):
    return list(csv.DictReader(open(p, newline="")))


def col(rows, k):
    return np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows])


def ddir(a, v, s):
    return f"{R}/{a}_{VV[v][0]}/coordinated/{T}/seed{s}"


TR = {(a, v): [rd(ddir(a, v, s) + "/episode_metrics.csv") for s in range(3)] for a, _, _ in AL for v in VV}
TE = {
    (a, v): [
        sum([rd(ddir(a, v, s) + f"/test_heldout_seed{t}/episode_metrics.csv") for t in (100, 101, 102)], [])
        for s in range(3)
    ]
    for a, _, _ in AL
    for v in VV
}
ONtr = [rd(f"{R}/baselines_S5pos/{T}/train_seed{s}/always_active/episode_metrics.csv") for s in range(3)]
ON = sum([rd(f"{R}/baselines_S5pos/{T}/test_seed{t}/always_active/episode_metrics.csv") for t in (100, 101, 102)], [])
for k, ms in TR.items():
    for s in range(3):
        assert [r["sim_seed"] for r in ms[s]] == [r["sim_seed"] for r in ONtr[s]], k
for ms in TE.values():
    for m in ms:
        assert [r["sim_seed"] for r in m] == [r["sim_seed"] for r in ON]
M = {
    "team": lambda r, o: col(r, "team_reward"),
    "ec": lambda r, o: 100 * col(r, "energy") / col(o, "energy"),
    "ee": lambda r, o: 100 * col(r, "ee") / col(o, "ee"),
    "jain": lambda r, o: col(r, "jain_util"),
    "depth": lambda r, o: col(r, "share_sm1") + 2 * col(r, "share_sm2") + 3 * col(r, "share_sm3"),
    "lost": lambda r, o: 100 * col(r, "dropped") / col(r, "arrivals"),
    "sinr": lambda r, o: col(r, "sinr_mean_db"),
    "gain": lambda r, o: col(r, "team_reward") - col(o, "team_reward"),
}


def lost(rows):
    return 100 * col(rows, "dropped").sum() / col(rows, "arrivals").sum()


LOST = {k: lost(sum(ms, [])) for k, ms in TE.items()}
LON = lost(ON)


def tests(a, v, m):
    return np.nanmean(np.stack([M[m](x, ON) for x in TE[(a, v)]]), axis=0)


def nr(vs, step, lo=None):
    v = np.concatenate([np.ravel(x) for x in vs])
    v = v[np.isfinite(v)]
    l, h = np.floor(v.min() / step) * step, np.ceil(v.max() / step) * step
    return (max(l, lo) if lo is not None else l, h)


def fin(fig, ax, path, title, xl, yl, ylim, better, ncol, ltitle=None, right=1):
    if path not in FIGURE:  # drawn for checking only, not in the report
        plt.close(fig)
        return
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left")
    ax.set_xlabel(xl, fontsize=12)
    ax.set_ylabel(yl, fontsize=12)
    if ylim:
        ax.set_ylim(*ylim)
    ax.tick_params(labelsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    foot = {"higher": "↑ Higher is better", "lower": "↓ Lower is better"}.get(better)
    if foot:
        fig.text(0.01, 0.012, foot, fontsize=9, color=MUT)
    h, l = ax.get_legend_handles_labels()
    b = 0.02
    if l:
        rows = -(-len(l) // ncol) + (1 if ltitle else 0)
        fig.legend(
            h,
            l,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.045 if foot else 0.015),
            ncol=ncol,
            fontsize=11,
            framealpha=0.9,
            title=ltitle,
            title_fontsize=9,
        )
        b = (0.07 if foot else 0.04) + 0.055 * rows
    fig.tight_layout(rect=(0, b, right, 1))
    fig.savefig(out_path(path), dpi=150)
    plt.close(fig)


def band(ax, ys, c, lab, ls="-"):
    x = np.arange(1, ys.shape[1] + 1)
    sm = np.stack([g1(y, 4) for y in ys])
    m, s = sm.mean(0), sm.std(0)
    ax.plot(x, ys.mean(0), color=c, lw=1, alpha=0.3)
    ax.fill_between(x, m - s, m + s, color=c, alpha=0.15, lw=0)
    ax.plot(x, m, color=c, lw=2, label=lab)


def trs(a, v, m):
    return np.stack([M[m](TR[(a, v)][s], ONtr[s]) for s in range(3)])


TM = {
    "team": ("team reward", "Team reward", (-100, 350), "higher"),
    "ec": ("energy consumption", "% of always-on", None, "lower"),
    "ee": ("energy efficiency", "% of always-on", None, "higher"),
    "jain": ("load balance", "Jain index", (0.70, 1.0), "higher"),
    "depth": ("average sleep depth", "Sleep level (0 = Active, 3 = SM3)", (0, 3), None),
}
rng = {"ec": (20, 100), "ee": (100, 350)}
for i, (v, (_, vn)) in enumerate(VV.items()):
    for j, (m, (t, yl, yr, b)) in enumerate(TM.items()):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for a, n, c in AL:
            band(ax, trs(a, v, m), c, n)
        ax.set_xlim(0, 1000)
        fin(fig, ax, f"T{i+1}{j+1}_train_{v}_{m}", f"Training: {t} — {vn}", "Training episode", yl, yr or rng[m], b, 3)
fig, ax = plt.subplots(figsize=(8, 4.5))
band(ax, trs("ppo_std", "sw", "team"), "#4b1d7a", "PPO, SW only (darker)")
band(ax, trs("ppo_std", "swlb", "team"), "#8a3fc9", "PPO, SW + LB")
ax.set_xlim(0, 1000)
fin(
    fig,
    ax,
    "T31_train_ppo_sw_vs_swlb",
    "Training: PPO, SW only vs SW + LB",
    "Training episode",
    "Team reward",
    (-100, 350),
    "higher",
    2,
)
X = np.arange(1, 151)
BANDS = [
    ("Excellent", 20, 99, "#1a7f37"),
    ("Good", 13, 20, "#4cae4c"),
    ("Fair", 0, 13, "#e3a008"),
    ("Poor", -99, 0, "#d1242f"),
]
SM = {
    "ec": ("Energy consumption", "% of always-on", "lower"),
    "lost": ("Data lost", "% of arriving data", "lower"),
    "gain": ("Team reward gain over always-on, same episode", "Gain over always-on", "higher"),
    "ee": ("Energy efficiency", "% of always-on", "higher"),
    "sinr": ("SINR", "SINR (dB)", "higher"),
    "jain": ("Load balance", "Jain index", "higher"),
    "depth": ("Average sleep depth", "Sleep level (0 = Active, 3 = SM3)", None),
}


def lim(m):
    vs = [tests(a, v, m) for a, _, _ in AL for v in VV] + [M[m](ON, ON)]
    return {
        "ec": (30, 110),
        "lost": (0, nr(vs, 5)[1]),
        "gain": nr(vs, 50),
        "ee": (nr(vs, 25)[0] - 25, nr(vs, 25)[1]),
        "sinr": (-5, 30),
        "jain": (nr(vs, 0.05)[0], 1.0),
        "depth": (0, 3),
    }[m]


def line(ax, y, c, lab, ls="-"):
    ax.plot(X, y, color=c, lw=1, alpha=0.3, ls=ls)
    ax.plot(X, g1(y, 1), color=c, lw=2, ls=ls, label=lab)


def tx(ax):
    ax.set_xlim(1, 150)
    ax.set_xticks([1, 25, 50, 75, 100, 125, 150])


for i, (v, (_, vn)) in enumerate(VV.items()):
    for j, (m, (t, yl, b)) in enumerate(SM.items()):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        yr = lim(m)
        if m == "sinr":
            for n, lo, hi, c in BANDS:
                A, B = max(lo, yr[0]), min(hi, yr[1])
                ax.axhspan(A, B, color=c, alpha=0.08, lw=0)
                if lo > yr[0]:
                    ax.axhline(lo, color=c, ls="--", lw=0.8, alpha=0.6)
                ax.text(1.01, (A + B) / 2, n, transform=ax.get_yaxis_transform(), fontsize=9, va="center", color=c)
        for a, n, c in AL:
            line(ax, tests(a, v, m), c, f"{n} — {LOST[(a,v)]:.2f}% lost")
        yo = M[m](ON, ON)
        if m in ("ec", "ee", "gain"):
            ax.plot(X, yo, color=GREY, ls="--", lw=1.6, label=f"Always-on — {LON:.2f}% lost")
        else:
            line(ax, yo, GREY, f"Always-on — {LON:.2f}% lost", "--")
        tx(ax)
        fin(
            fig,
            ax,
            f"R{i+1}{j+1}_test_{v}_{m}",
            f"{t} — {vn}",
            "Test episode",
            yl,
            yr,
            b,
            2,
            "Labels: data lost (150 test episodes)",
            0.97 if m == "sinr" else 1,
        )


# load balancing effect bars
def ov(a, v, m):
    if m == "saved":
        return 100 * (1 - np.mean([col(x, "energy").sum() for x in TE[(a, v)]]) / col(ON, "energy").sum())
    if m == "lost":
        return LOST[(a, v)]
    return np.mean([col(x, "jain_util").mean() for x in TE[(a, v)]])


for j, (m, t, yl, yr, b, f) in enumerate(
    [
        ("saved", "Energy saved: SW only vs SW + LB", "% of always-on's energy", (0, 70), "higher", "{:.1f}"),
        ("lost", "Data lost: SW only vs SW + LB", "% of arriving data", (0, 24), "lower", "{:.2f}"),
        ("jain", "Load balance: SW only vs SW + LB", "Jain index", (0.85, 1.0), "higher", "{:.3f}"),
    ]
):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (a, n, c) in enumerate([AL[1], AL[0], AL[2]]):
        for k, v in enumerate(VV):
            y = ov(a, v, m)
            ax.bar(
                i + (k - 0.5) * 0.36,
                y,
                0.33,
                color=c,
                alpha=0.45 if k == 0 else 1,
                hatch="///" if k == 0 else None,
                edgecolor="white",
            )
            ax.annotate(
                f.format(y),
                (i + (k - 0.5) * 0.36, y),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=10,
            )
    ax.set_xticks(range(3))
    ax.set_xticklabels(["PPO", "Double DQN", "Tabular Q"])
    ax.bar(0, 0, color="#777", alpha=0.45, hatch="///", edgecolor="white", label="SW only (light, hatched)")
    ax.bar(0, 0, color="#777", label="SW + LB (full colour)")
    fin(fig, ax, f"L{j+1}_effect_{m}", t, "", yl, yr, b, 2)
for j, m in enumerate(["gain", "lost"]):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    t, yl, b = SM[m]
    line(ax, tests("ppo_std", "sw", m), "#4b1d7a", f"PPO, SW only (darker) — {LOST[('ppo_std','sw')]:.2f}% lost")
    line(ax, tests("ppo_std", "swlb", m), "#8a3fc9", f"PPO, SW + LB — {LOST[('ppo_std','swlb')]:.2f}% lost")
    if m == "gain":
        ax.axhline(0, color=GREY, ls="--", lw=1.6, label=f"Always-on — {LON:.2f}% lost")
    else:
        line(ax, M[m](ON, ON), GREY, f"Always-on — {LON:.2f}% lost", "--")
    vs = [tests("ppo_std", v, m) for v in VV]
    tx(ax)
    fin(
        fig,
        ax,
        f"L{j+4}_ppo_{m}",
        f"PPO: {t[0].lower()+t[1:]}\nSW only vs SW + LB",
        "Test episode",
        yl,
        nr(vs, 50) if m == "gain" else (0, nr(vs, 2.5)[1]),
        b,
        2,
        "Labels: data lost (150 test episodes)",
    )
# breakdown
TERMS = [
    ("power", "Energy (power)", "#2a78d6"),
    ("dropped", "Data lost", "#eb6834"),
    ("low", "Low SINR", "#1baf7a"),
    ("overflow", "Overflow", "#eda100"),
    ("queue", "Queue (buffer)", "#e87ba4"),
    ("switch", "Switching", "#008300"),
    ("imbalance", "Load imbalance", "#6250d6"),
]


def terms(rows):
    f = lambda k: col(rows, k).mean()
    return {
        "power": 2 * f("energy"),
        "dropped": f("dropped") / 5,
        "low": 200 * f("low_sinr_share"),
        "overflow": f("overflow_steps") / 5,
        "queue": 0.5 * 200 * f("mean_buffer"),
        "switch": 0.1 * f("switches") / 5,
        "imbalance": 200 * (1 - f("jain")),
    }


on = terms(ON)
BD = {}
for v in VV:
    rows = []
    for a, n, c in AL:
        r = sum(TE[(a, v)], [])
        t = terms(r)
        raw = col(r, "team_reward_raw").mean()
        d = {k: -2 * (t[k] - on[k]) for k, _, _ in TERMS}
        net = 2 * (raw - col(ON, "team_reward_raw").mean())
        d["low"] = net - sum(x for k, x in d.items() if k != "low")
        rows.append((n, d, net))
    BD[v] = sorted(rows, key=lambda r: -r[2])
xl = [1e9, -1e9]
for v in VV:
    for n, d, net in BD[v]:
        xl[0] = min(xl[0], sum(x for x in d.values() if x < 0))
        xl[1] = max(xl[1], sum(x for x in d.values() if x > 0))
for i, v in enumerate(VV):
    fig, ax = plt.subplots(figsize=(8, 4.65))
    for yi, (n, d, net) in zip((2, 1, 0), BD[v]):
        r = l = 0.0
        for k, _, c in TERMS:
            x = d[k]
            ax.barh(yi, x, left=r if x >= 0 else l, color=c, edgecolor="white", lw=1.5, height=0.6)
            if x >= 0:
                r += x
            else:
                l += x
        ax.plot(net, yi, "D", color="#0b0b0b", ms=6, zorder=4)
        ax.annotate(f"net {net:+.1f}", (r, yi), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9.5)
    ax.axvline(0, color=MUT, lw=1)
    ax.set_yticks((2, 1, 0))
    ax.set_yticklabels([r[0] for r in BD[v]], fontsize=11)
    ax.set_xlim(xl[0] - 20, xl[1] + 85)
    ax.set_xlabel("Change in team reward vs always-on, per episode (← costs · gains →)", fontsize=11)
    ax.set_title(f"Reward breakdown vs always-on — {VV[v][1]}", fontsize=13, fontweight="bold", loc="left")
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.legend(
        [plt.Rectangle((0, 0), 1, 1, color=c) for *_, c in TERMS]
        + [plt.Line2D([], [], marker="D", ls="none", color="#0b0b0b")],
        [l for _, l, _ in TERMS] + ["Net"],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=4,
        fontsize=9.5,
        framealpha=0.9,
    )
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    fig.savefig(out_path(f"B{i+1}_breakdown_{v}"), dpi=150)
    plt.close(fig)
# validation
for i, (a, n, c) in enumerate([AL[1], AL[0], AL[2]]):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for s, ls in zip(range(3), ("-", "--", ":")):
        j = json.load(open(ddir(a, "swlb", s) + "/selection.json"))
        x = [int(q["checkpoint"].split("_")[1]) for q in j["scores"]]
        y = np.array([q["mean_team_reward"] for q in j["scores"]])
        ax.plot(
            x,
            np.maximum(y, -100),
            color=c,
            ls=ls,
            marker="o",
            ms=4,
            lw=1.8,
            label="each line: one training run" if s == 0 else None,
        )
        k = x.index(int(j["selected_checkpoint"].split("_")[1]))
        ax.plot(
            x[k], y[k], "*", ms=17, color=c, mec="black", mew=1.1, zorder=5, label="chosen copy" if s == 0 else None
        )
        for q, z in zip(x, y):
            if z < -100:
                ax.plot(q, -97, "v", color=MUT, ms=8)
                ax.annotate(f"{z:.1f}", (q, -97), xytext=(7, 5), textcoords="offset points", fontsize=10, color=MUT)
    ax.set_xlim(0, 1040)
    fin(
        fig,
        ax,
        f"V{i+1}_validation_{a}",
        f"Validation score of each saved copy — {n}",
        "Saved copy (training episode)",
        "Validation team reward",
        (-100, 350),
        "higher",
        2,
    )
print(f"{len(FIGURE)} figures saved in {OUT}")
