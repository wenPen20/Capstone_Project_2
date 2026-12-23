"""
layout_figure.py
----------------
Figure 3.3, an example network layout of the final environment (5 small cells, 50 users), drawn only from the
simulator's own values: the simulator writes the layout (cell and user positions, each user's area, the hotspot areas
and each user's serving cell at the first step) when it is started with its logging option --layoutFile.

    python figures/layout_figure.py                 # draw from results/full/c1-v4/layout/example_layout.csv
    python figures/layout_figure.py --run           # first play the episode (always-on) to write that file again

--run plays test seed 100, episode 1 with always-on (all cells awake, no offset), writes the layout file and checks
that the episode's results equal the saved always-on test row (the logging option changes nothing).
Output: figures/method/fig3_3_example_layout.png
"""

import csv
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CSV = os.path.join(ROOT, "results", "full", "c1-v4", "layout", "example_layout.csv")
SAVED = os.path.join(ROOT, "results", "full", "c1-v4", "baselines_S5pos", "cells5_ue50", "test_seed100", "always_active", "episode_metrics.csv")
PNG = os.path.join(ROOT, "figures", "method", "fig3_3_example_layout.png")
CELL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]


def run(port=5741):
    from stage2.marl_baselines import always_active
    from stage2.marl_lib import episode_seed, play_episode
    from stage2.multicell_env import MultiCellEnv
    os.makedirs(os.path.dirname(CSV), exist_ok=True)
    env = MultiCellEnv(n_cells=5, n_ue=50, version="alone", episode_seed_fn=lambda i: episode_seed(100, i), port=port,
                       reward_mult=2.0, reward_offset=1.2, weights={"action": "sw", "layoutFile": CSV})
    try:
        st = play_episode(env, always_active)[0].summary(1, env.current_sim_seed, 0)
    finally:
        env.close()
    saved = list(csv.DictReader(open(SAVED)))[0]
    keys = ("team_reward", "energy", "served", "arrivals", "dropped", "ee", "switches", "sinr_mean_db")
    diff = max(abs(float(st[k]) - float(saved[k])) for k in keys)
    print(f"layout episode vs the saved always-on test row: largest difference {diff:g} ({'identical' if diff <= 1e-9 else 'DIFFERENT'})")


def draw():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    rows = list(csv.DictReader(open(CSV)))
    cells = [r for r in rows if r["kind"] == "cell"]
    ues = [r for r in rows if r["kind"] == "ue"]
    cx = np.array([float(r["x_m"]) for r in cells])
    cy = np.array([float(r["y_m"]) for r in cells])
    hot = [int(r["is_hot"]) for r in cells]
    col = CELL_COLORS
    isd = 150.0
    x0, x1, y0, y1 = cx.min() - isd / 2, cx.max() + isd / 2, cy.min() - isd / 2, cy.max() + isd / 2   # where users are dropped
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    # areas: each point belongs to its nearest cell (as each user's area in the simulator); hotspot areas hatched
    gx, gy = np.meshgrid(np.linspace(x0, x1, 451), np.linspace(y0, y1, 301))
    near = np.argmin((gx[..., None] - cx) ** 2 + (gy[..., None] - cy) ** 2, axis=-1)
    for c in range(len(cells)):
        m = np.where(near == c, 1.0, np.nan)
        ax.contourf(gx, gy, m, levels=[0.5, 1.5], colors=[col[c]], alpha=0.07)
        if hot[c]:
            hz = ax.contourf(gx, gy, m, levels=[0.5, 1.5], colors="none", hatches=["////"])
            for coll in getattr(hz, "collections", [hz]):
                coll.set_edgecolor("#9a9891")
                coll.set_linewidth(0)
    ax.contour(gx, gy, near, levels=np.arange(len(cells)) + 0.5, colors="#9a9891", linewidths=0.9, linestyles="--")
    for r in ues:
        s = int(r["serving_first_step"])
        x, y = float(r["x_m"]), float(r["y_m"])
        if s < 0:
            ax.plot(x, y, "x", color="#52514e", markersize=7)
        else:
            ax.plot(x, y, "o", color=col[s], markersize=6.5, markeredgecolor="white", markeredgewidth=0.6, zorder=3)
    for c in range(len(cells)):
        ax.plot(cx[c], cy[c], "^", color=col[c], markersize=15, markeredgecolor="#0b0b0b", markeredgewidth=1.2, zorder=4)
        ax.annotate(f"C{c + 1}", (cx[c], cy[c]), xytext=(9, 7), textcoords="offset points", fontsize=12, fontweight="bold", color="#0b0b0b", zorder=5)
    ax.annotate("", xy=(cx[0], y0 + 12), xytext=(cx[0] + isd, y0 + 12), arrowprops=dict(arrowstyle="<->", color="#0b0b0b", linewidth=1.2))
    ax.text(cx[0] + isd / 2, y0 + 17, "150 m", ha="center", va="bottom", fontsize=10)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)", fontsize=11)
    ax.set_ylabel("y (m)", fontsize=11)
    ax.tick_params(labelsize=9.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    served = sum(1 for r in ues if int(r["serving_first_step"]) >= 0)
    h = [Line2D([], [], linestyle="none", marker="^", color="#c9c7c0", markeredgecolor="#0b0b0b", markersize=11, label="Small cell (C1–C5)"),
         Line2D([], [], linestyle="none", marker="o", color="#9a9891", markeredgecolor="white", markersize=7,
                label="User, coloured by its serving cell at the first step"),
         Line2D([], [], color="#9a9891", linestyle="--", linewidth=0.9, label="Area boundary (nearest cell)"),
         Patch(facecolor="white", edgecolor="#52514e", hatch="////", label="Hotspot area")]
    if served < len(ues):
        h.append(Line2D([], [], linestyle="none", marker="x", color="#52514e", label="User not served"))
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.085), ncol=2, fontsize=9.5, framealpha=0.9)
    fig.suptitle("Example network layout — 5 small cells, 50 users", fontsize=13, fontweight="bold", x=0.01, ha="left")
    hot_names = ", ".join(f"C{c + 1}" for c in range(len(cells)) if hot[c]) or "none"
    fig.text(0.01, 0.012, "Users are dropped uniformly and are static · each user's area is its nearest cell\n"
             f"hotspot area(s) in this episode: {hot_names} (1.5 × the other areas' demand)\n"
             "serving cell with all cells awake and no offset (signal strength incl. shadowing, load-aware) · no results",
             fontsize=8.3, color="#52514e")
    fig.tight_layout(rect=(0, 0.2, 1, 0.95))
    os.makedirs(os.path.dirname(PNG), exist_ok=True)
    fig.savefig(PNG, dpi=150)
    plt.close(fig)
    print(os.path.relpath(PNG, ROOT), f"(users served at the first step: {served} of {len(ues)}; hotspots: {hot_names})")


if __name__ == "__main__":
    if "--run" in sys.argv[1:]:
        run()
    draw()
