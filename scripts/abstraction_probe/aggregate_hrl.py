"""Stage 3 summary: per-arm mean / sd over seeds of the last 10% of each run.

    python scripts/abstraction_probe/aggregate_hrl.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path("runs/hyper_hrl")
ARMS = ("H0", "H1", "H2", "H3", "H4", "H4J", "H5", "H4P")
KEYS = ("crafter_score22", "crafter_score21", "episode_length", "episode_return",
        "option/success_rate", "option/timeout_rate", "option/candidates_mean",
        "survival/low_drink_right_choice", "survival/low_food_right_choice",
        "survival/low_energy_right_choice", "survival/low_health_right_choice",
        "survival/low_drink_decision_frac", "survival/low_energy_decision_frac",
        "achievements/collect_diamond", "achievements/make_iron_pickaxe",
        "achievements/make_iron_sword", "achievements/defeat_zombie", "achievements/eat_plant",
        "codes/near_perplexity", "codes/far_perplexity", "sel/entropy",
        "vq/ce", "vq/far_mse")


def tail_mean(rows, key, frac=0.1):
    vals = [r[key] for r in rows if key in r]
    if not vals:
        return None
    n = max(1, int(len(vals) * frac))
    return float(np.mean(vals[-n:]))


out = {}
for arm in ARMS:
    per_seed = {}
    for d in sorted(ROOT.glob(f"hrl_{arm}_s*")):
        rows = [json.loads(l) for l in (d / "progress.jsonl").read_text().splitlines() if l.strip()]
        if not rows:
            continue
        per_seed[d.name] = {"env_steps": rows[-1]["env_steps"],
                            **{k: tail_mean(rows, k) for k in KEYS}}
    if not per_seed:
        continue
    agg = {}
    for k in KEYS:
        v = [s[k] for s in per_seed.values() if s[k] is not None]
        if v:
            agg[k] = {"mean": float(np.mean(v)), "sd": float(np.std(v)), "n": len(v)}
    out[arm] = {"seeds": per_seed, "mean": agg}

Path("runs/abstraction_probe/summary").mkdir(parents=True, exist_ok=True)
Path("runs/abstraction_probe/summary/hyper_hrl.json").write_text(json.dumps(out, indent=2))
show = ("crafter_score22", "episode_length", "option/success_rate",
        "survival/low_drink_right_choice", "survival/low_energy_right_choice",
        "achievements/collect_diamond", "codes/far_perplexity", "vq/far_mse")
print("arm   n  " + "  ".join(f"{k.split('/')[-1][:14]:>14}" for k in show))
for arm, r in out.items():
    cells = []
    for k in show:
        m = r["mean"].get(k)
        cells.append(f"{m['mean']:8.3f}±{m['sd']:5.2f}" if m else f"{'-':>14}")
    n = max((v["n"] for v in r["mean"].values()), default=0)
    print(f"{arm:5} {n}  " + "  ".join(cells))
