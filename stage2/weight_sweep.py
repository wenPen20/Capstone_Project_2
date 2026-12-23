"""
weight_sweep.py
---------------
Reward-weight and SINR-threshold sweep: trains every setting of the fixed grid stage2/sweep_grid_v1.json for each
algorithm, one run at a time, by calling stage2/marl_train.py --run-type=sweep (training seed 0, 1,000 episodes,
checkpoints every 100, chosen on validation seeds 200-202 x 10 episodes; no test).

    python stage2/weight_sweep.py [--only=S0,S5] [--algos=double_dqn] [--seeds=1,2] [--reward-scale=0.5] [--dry-run]

--seeds: training seeds (default: the grid's seed 0). --reward-scale: every reward times this constant; the output
folder is <setting>_rs<value>/. Every run's full output goes to results/sweep/<environment version>/logs/
<algo>_<setting>_seed<k>.log; if a run stops, the last 60 lines of its log are printed.
Order: setting by setting (S0 Double DQN, S0 PPO, S1 Double DQN, ...). Output:
results/sweep/<environment version>/<algo>_swlb/coordinated/cells5_ue50/<setting>/seed0/. A complete run is skipped (so
a stopped sweep can be resumed); an incomplete run folder stops the sweep (move it aside first). Each run passes every
weight of its setting explicitly (--wP --wD --wS --wLb --sinr-threshold) and --assoc-sinr from the grid. Before each
run it waits (up to 120 s) until the simulator port is free.
The summary table of the sweep is results/sweep/c1-v4/summary/sweep_table.csv.
"""

import json
import os
import socket
import subprocess
import sys
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from stage2.marl_lib import RESULTS
from stage2.multicell_env import ENV_VERSION

GRID = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sweep_grid_v1.json")


def run_dir(algo, g, setting, seed=None):
    e = g["environment"]
    return os.path.join(RESULTS, "sweep", ENV_VERSION, f"{algo}_swlb", e["version"], f"cells{e['cells']}_ue{e['ues']}", setting,
                        f"seed{g['training']['seed'] if seed is None else seed}")


def wait_for_port(port=5555, timeout=120.0):
    """True once nothing listens on the simulator port (the same test as utils.check_one_run_at_a_time)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("0.0.0.0", port))
            return True
        except OSError:
            time.sleep(2)
        finally:
            s.close()
    return False


def command(algo, g, setting, seed, scale=None):
    e, w = g["environment"], g["settings"][setting]
    name = setting if scale is None else f"{setting}_rs{scale:g}"
    return [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "marl_train.py"), "--run-type=sweep",
            f"--algo={algo}", f"--version={e['version']}", f"--cells={e['cells']}", f"--ues={e['ues']}", f"--action={e['action']}",
            f"--offset-db={e['offsetDb']}", f"--setting={name}", f"--seed={seed}",
            f"--wP={w['wP']}", f"--wD={w['wD']}", f"--wS={w['wS']}", f"--wLb={w['wLb']}",
            f"--sinr-threshold={w['sinrThresholdDb']}", f"--assoc-sinr={g['assocSinrDb']}"] + \
           ([f"--reward-scale={scale}"] if scale is not None else [])


def main(argv):
    g = json.load(open(GRID))
    if g["environment"]["env_version"] != ENV_VERSION:
        raise SystemExit(f"the grid is for {g['environment']['env_version']}, the config says {ENV_VERSION}")
    only = next((a.split("=", 1)[1].split(",") for a in argv if a.startswith("--only=")), list(g["settings"]))
    algos = next((a.split("=", 1)[1].split(",") for a in argv if a.startswith("--algos=")), g["algorithms"])
    seeds = next(([int(x) for x in a.split("=", 1)[1].split(",")] for a in argv if a.startswith("--seeds=")), [g["training"]["seed"]])
    scale = next((float(a.split("=", 1)[1]) for a in argv if a.startswith("--reward-scale=")), None)
    dry = "--dry-run" in argv
    plan = [(s, a, k) for s in g["settings"] if s in only for k in seeds for a in g["algorithms"] if a in algos]
    logs = os.path.join(RESULTS, "sweep", ENV_VERSION, "logs")
    t_all = time.time()
    for i, (s, a, k) in enumerate(plan, 1):
        d = run_dir(a, g, s if scale is None else f"{s}_rs{scale:g}", k)
        meta = os.path.join(d, "run_meta.json")
        if os.path.exists(meta) and json.load(open(meta)).get("status") == "complete":
            print(f"[sweep] {i}/{len(plan)} {s} {a} seed {k}: complete, skipped", flush=True)
            continue
        if os.path.exists(d):
            raise SystemExit(f"[sweep] {d} exists but is not complete; move it aside first (nothing is overwritten).")
        cmd = command(a, g, s, k, scale) + (["--no-gui"] if "--no-gui" in argv else [])
        print(f"[sweep] {i}/{len(plan)} {s} {a} seed {k}: {' '.join(cmd[2:])}", flush=True)
        if dry:
            continue
        if not wait_for_port():
            raise SystemExit("[sweep] stopped: the simulator port 5555 is still busy after 120 s")
        t0 = time.time()
        os.makedirs(logs, exist_ok=True)
        log = os.path.join(logs, f"{a}_{s}{'' if scale is None else f'_rs{scale:g}'}_seed{k}.log")
        with open(log, "w") as lf:   # the full output, stderr included
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in p.stdout:
                lf.write(line)
                lf.flush()
                sys.stdout.write(line)
            rc = p.wait()
        m = json.load(open(meta)) if os.path.exists(meta) else {}
        ok = rc == 0 and m.get("status") == "complete" and m.get("all_episodes_complete")
        print(f"[sweep] {i}/{len(plan)} {s} {a} seed {k}: {'OK' if ok else 'FAILED'} in {(time.time() - t0) / 60:.1f} min "
              f"(selected {m.get('selected_checkpoint')}; total {(time.time() - t_all) / 60:.1f} min)", flush=True)
        if not ok:
            print(f"[sweep] last 60 lines of {log}:", flush=True)
            for line in open(log).read().splitlines()[-60:]:
                print(f"[sweep][log] {line}", flush=True)
            raise SystemExit(f"[sweep] stopped: {s} {a} seed {k} (exit {rc}, status {m.get('status')})")
    print("[sweep] ALL DONE" if not dry else "[sweep] dry run done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
