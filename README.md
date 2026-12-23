# Enhancing Energy Efficiency in Small Cell Networks Using AI Approach

Student ID 24014086 · Bachelor of Software Engineering (Hons) · Sunway University

## What it does

Five small cells serve 50 users in an ns-3 simulation. Each cell has its own reinforcement learning (RL) agent. Every
0.1 s the agent chooses the cell's **sleep level** (Active, SM1, SM2 or SM3) and a **load-balancing offset**
(−6, 0 or +6 dB), which moves users between neighbouring cells. Deeper sleep saves more energy but can lose data, so the
agents learn to balance energy against service. Three algorithms are compared: **Double DQN**, **PPO** and **Tabular
Q-learning**, first with sleep-wake only and then with load balancing added. The simulator talks to the Python agents
through ns3-gym.

## Research objectives

- To investigate a reinforcement learning-based sleep-wake mechanism for small cell base stations, using a separate RL
  agent for each cell.
- To compare the sleep-wake mechanism alone with a combined sleep-wake and load-balancing mechanism in terms of energy
  saving and network performance.
- To evaluate the effectiveness of different reinforcement learning algorithms in controlling the combined sleep-wake
  and load-balancing mechanism, based on energy consumption, energy efficiency and network performance.

## Main results (average over 150 test episodes)

| Policy | Sleep-wake only: energy saved | Data lost | With load balancing: energy saved | Data lost |
|---|---|---|---|---|
| PPO | 47.6% | 2.74% | 48.6% | 0.85% |
| Double DQN | 48.0% | 6.66% | 57.7% | 10.95% |
| Tabular Q-learning | 54.5% | 14.58% | 57.6% | 19.89% |
| Always-on | 0% | 0.35% | 0% | 0.35% |

PPO gave the best balance, because the other two saved more energy but lost much more data.

Energy saved is relative to always-on (every cell always Active) on the same test episodes; data lost is all data
dropped divided by all data arriving. Each learner's figure is the mean over repeated independent runs.

## Quick demo

After the setup below, from the repository folder:

    python stage2/marl_demo.py                 # PPO on test episode 1, next to always-on
    python stage2/marl_demo.py --algo=all      # PPO, Double DQN and Tabular Q-learning
    python stage2/marl_demo.py --algo=double_dqn --episode=7

The demo loads the trained models (sleep-wake with load balancing), plays one test episode and always-on on exactly
the same traffic, prints a live table (each cell's load, sleep level and offset), ends with a summary (energy saved,
data lost, average SINR, Jain's index, team reward, sleep-level changes) and saves a figure in `demo_output/`. It
needs no display window. One episode differs from the 150-episode averages above. A run takes about 5–10 seconds,
also with `--algo=all`. At the start, Gym (used by ns3-gym) prints a notice that it is no longer maintained; it is
harmless. The demo also checks its numbers against the saved test results and prints "identical".

## Folder map

| Folder | Contents |
|---|---|
| `multicell/` | the ns-3 simulator of the five-cell network (`multicell-sim.cc`) |
| `agents/` | the three learning algorithms (`double_dqn.py`, `ppo_std.py`, `tabular_q_learning.py`) and `paths.py` |
| `stage2/` | the environment wrapper, training, always-on baseline, statistics, reward-weight sweep, demo and settings (`config_option1.json`, `sweep_grid_v1.json`) |
| `figures/` | `report_figures.py` (Figures 4.1–4.33), `layout_figure.py` (Figure 3.3), the drawn figures (`report/`, `method/`) |
| `results/full/c1-v4/` | the trained models and test results behind the report, and the statistics (`stats_*`) |
| `results/sweep/c1-v4/summary/` | the summary table of the reward-weight sweep |

Names used in the folders:

| Name | Meaning in the report |
|---|---|
| `c1-v4`, `cells5_ue50` | the final environment, 5 cells and 50 users |
| `S5pos` | the final reward (equal weights, made positive: 2 × (1.2 + reward)) |
| `S5pos_swlb` | sleep-wake with load balancing (the main design); without `_swlb`: sleep-wake only |
| `coordinated` | each agent also sees its neighbours and all agents share the team reward |
| `alone_shared` | acting alone (own inputs only) |
| `ppo_std`, `double_dqn`, `tabular_T2` | PPO, Double DQN, Tabular Q-learning |
| `baselines_S5pos` | always-on |
| `seed0`, `seed1`, `seed2` | the repeated independent runs; `test_heldout_seed100–102` are the test episodes |

Each run folder holds the selected model (`selected.pt` or `selected.pkl`), its settings and timings
(`run_meta.json`), the checkpoint choice on the validation episodes (`selection.json`), and the training and test
results per episode (`episode_metrics.csv`).

## Setup

Tested on Ubuntu 24.04 (also under WSL) with Python 3.12.

1. Install ns-3.40 with the ns3-gym module (`contrib/opengym`), following the ns3-gym instructions, and build it once:

        cd ns-allinone-3.40/ns-3.40
        ./ns3 configure --enable-examples
        ./ns3 build

2. Put this repository inside ns-3's `scratch` folder as `scratch/Capstone_Project_2` (copy the unzipped folder there,
   or clone the repository there), then build the simulator from the `ns-3.40` folder:

        ./ns3 build scratch/Capstone_Project_2/multicell/multicell-sim

   This builds `build/scratch/Capstone_Project_2/multicell/ns3.40-multicell-sim-default` (about 20 seconds).

3. Create a Python environment and install the packages, including ns3-gym's Python package from ns-3:

        python3 -m venv .venv && source .venv/bin/activate
        pip install -r scratch/Capstone_Project_2/requirements.txt
        pip install ./contrib/opengym/model/ns3gym

Run every command below from `ns-3.40/scratch/Capstone_Project_2`. The scripts find ns-3 and the simulator by
themselves (`agents/paths.py`; `CP2_NS3_ROOT`, `CP2_SIM_BINARY` and `CP2_RESULTS_DIR` can override them).

## How to train, test, get the statistics and draw the figures

**Train and test.** One command trains one algorithm for the repeated independent runs, one after another (1,000 episodes each),
chooses the best checkpoint on the validation episodes and tests it on the 150 test episodes. The settings are the
defaults in `stage2/config_option1.json`.

    # sleep-wake with load balancing (coordinated); use --version=alone_shared for acting alone
    python stage2/marl_train.py --algo=ppo_std    --version=coordinated --action=swlb --cells=5 --ues=50 --variant=S5pos --reward-mult=2 --reward-offset=1.2
    python stage2/marl_train.py --algo=double_dqn --version=coordinated --action=swlb --cells=5 --ues=50 --variant=S5pos --reward-mult=2 --reward-offset=1.2
    python stage2/marl_train.py --algo=tabular    --version=coordinated --action=swlb --cells=5 --ues=50 --variant=T2_S5pos --reward-mult=2 --reward-offset=1.2 --tab-q0=151.4 --tab-bins=bins-v3-small
    # sleep-wake only: the same commands with --action=sw

**Always-on**, on the test episodes and on the training traffic (the reference of the training figures):

    python stage2/marl_baselines.py --test     --variant=S5pos --reward-mult=2 --reward-offset=1.2
    python stage2/marl_baselines.py --training --variant=S5pos --reward-mult=2 --reward-offset=1.2

New runs refuse to overwrite the saved results; to train again, move the saved run folder aside or set
`CP2_RESULTS_DIR` to another folder. A run takes roughly 10–40 minutes, depending on the algorithm.

**Statistics** (paired comparisons with bootstrap confidence intervals, per-run totals and an overall comparison):

    python stage2/stage2_stats.py --set=S5pos    --out=results/full/c1-v4/stats_new_S5pos
    python stage2/stage2_stats.py --set=S5pos_sw --out=results/full/c1-v4/stats_new_S5pos_sw

**Figures** of the report (Figures 4.1–4.33 and Figure 3.3) from the saved results:

    python figures/report_figures.py --results results/full/c1-v4 --out figures/report
    python figures/layout_figure.py

**Reward-weight sweep** (the ten weight settings in `stage2/sweep_grid_v1.json`): `python stage2/weight_sweep.py`.

## Limitations and future work

The simulator uses a simplified radio and queue model rather than a full protocol stack, and the results come from one
network size and one traffic model. A more detailed LTE or 5G NR model, larger networks and real traffic traces are
future work.
