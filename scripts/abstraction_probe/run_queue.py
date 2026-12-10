"""Launch every abstraction-probe run, each in its own tmux session.

Runs at most ``--per-gpu`` sessions per GPU.  Each run's output goes to
``logs/abstraction_probe/{run_name}.log``.  Run this script itself inside a
tmux session (``abs_queue``) so it survives disconnects.
"""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PY = "/root/miniconda3/envs/craftax/bin/python"


def disc_specs(seeds):
    """Discounted future-event targets (successor-feature style), K16 d16."""
    return [(v, 16, 16, seed, "") for seed in seeds
            for v in ("disc_g0p9", "disc_g0p98", "disc_g0p995", "disc_multi")]


def dual_specs(seeds):
    """Two codebooks (near / far horizon), K_near=8, K_far in {4, 8}."""
    return [(v, 8, 16, seed, "") for seed in seeds
            for v in ("dual_res_Kf4", "dual_res_Kf8", "dual_ind_Kf4", "dual_ind_Kf8")]


def dual5_specs(seeds):
    """Independent two-codebook model with K_far=5 (K_near=8)."""
    return [("dual_ind_Kf5", 8, 16, seed, "") for seed in seeds]


def hyper_specs(seeds):
    """Context = hyperedge over achievements (mask-only path), K=8, sparsity sweep."""
    return [("hyper", 8, 16, seed, f"--sparsity {lam} --tag _l{str(lam).replace('.', 'p')}")
            for seed in seeds for lam in (0.01, 0.03, 0.1)]


def run_specs(seeds):
    specs = []
    for seed in seeds:
        for K in (1, 8, 16, 32):                       # A
            specs.append(("base", K, 16, seed, ""))
        for d in (8, 32):                              # B
            specs.append(("base", 16, d, seed, ""))
        for v in ("no_mask", "vq_with_c", "no_tau", "window_H300", "kmeans"):  # C
            specs.append((v, 16, 16, seed, ""))
        # window target overfits from ~2k steps: same model with a 2k warm-up
        specs.append(("window_H300", 16, 16, seed, "--warmup 2000 --tag _w2k"))
        specs.append(("gprev_mask", 16, 16, seed, ""))     # D
    return specs


def name_of(variant, K, d, seed, extra=""):
    if "--tag" in extra:
        variant = variant + extra.split("--tag")[1].split()[0]
    prefix = "" if variant == "base" else f"{variant}_"
    return f"{prefix}K{K}_d{d}_s{seed}"


def alive(session):
    return subprocess.run(["tmux", "has-session", "-t", session],
                          capture_output=True).returncode == 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--per-gpu", type=int, default=3)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--set", default="main", choices=("main", "disc", "dual", "hyper", "dual5"))
    a = p.parse_args()
    gpus = [int(g) for g in a.gpus.split(",")]
    seeds = [int(s) for s in a.seeds.split(",")]
    queue = {"main": run_specs, "disc": disc_specs, "dual": dual_specs, "hyper": hyper_specs, "dual5": dual5_specs}[a.set](seeds)
    logs = REPO / "logs" / "abstraction_probe"
    logs.mkdir(parents=True, exist_ok=True)
    running = {}  # session -> gpu
    print(f"[queue] {len(queue)} runs on GPUs {gpus} x {a.per_gpu}", flush=True)
    while queue or running:
        for s in [s for s in running if not alive(s)]:
            print(f"[queue] finished {s}", flush=True)
            running.pop(s)
        load = {g: sum(1 for v in running.values() if v == g) for g in gpus}
        while queue:
            g = min(gpus, key=lambda x: load[x])
            if load[g] >= a.per_gpu:
                break
            variant, K, d, seed, extra = queue.pop(0)
            name = name_of(variant, K, d, seed, extra)
            if (REPO / "runs/abstraction_probe/vq" / name / "metrics.json").exists():
                print(f"[queue] skip {name} (done)", flush=True)
                continue
            session = f"abs_{name}"
            log = logs / f"{name}.log"
            cmd = (
                f"cd {REPO} && export CUDA_VISIBLE_DEVICES={g} "
                f"XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 && "
                f"unset LD_LIBRARY_PATH PYTHONPATH && "
                f"{PY} -u -m craftax.abstraction_probe.{'hyper' if variant == 'hyper' else 'train'} --variant {variant} "
                f"--K {K} --code-dim {d} --seed {seed} {extra} > {log} 2>&1; "
                f"echo \"[exit] $?\" >> {log}"
            )
            subprocess.run(["tmux", "new-session", "-d", "-s", session, "bash", "-c", cmd], check=True)
            running[session] = g
            load[g] += 1
            print(f"[queue] start {session} gpu={g}", flush=True)  # noqa
            time.sleep(2)
        time.sleep(15)
    print("[queue] all runs finished", flush=True)


if __name__ == "__main__":
    main()
