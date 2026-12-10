"""Aggregate abstraction-probe runs: mean/std over seeds, ARI across seeds."""

from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score

KEYS = [
    "test/ce", "test/top1_acc", "test/ece", "test/tau_mae_log", "test/death_auroc",
    "test/bce", "test/event_auroc_macro",
    "test/mse", "test/r2_mean",
    "test/r2_mean_g0.9", "test/r2_death_g0.9", "test/r2_mean_g0.98", "test/r2_death_g0.98",
    "test/r2_mean_g0.995", "test/r2_death_g0.995",
    "nmi/inv/wood", "within_c/mi/vital/food", "within_c/mi/vital/drink", "within_c/mi/vital/energy",
    "within_gprev/mi/vital/energy",
    "codebook/perplexity", "codebook/active_codes", "mask/outdeg_mean_used",
    "nmi/condition_mean", "nmi/progress/c_id", "nmi/progress/num_unlocked", "nmi/progress/g_prev_id",
    "nmi/vital/health", "nmi/vital/food", "nmi/vital/drink", "nmi/vital/energy",
    "nmi/dist/threat", "nmi/nearest_entity", "nmi/inv/pickaxe_tier", "nmi/night",
    "within_c/code_entropy", "within_c/mi/condition_mean",
    "within_c/mi/vital/health", "within_c/mi/dist/threat", "within_c/mi/nearest_entity",
    "within_gprev/code_entropy", "within_gprev/mi/condition_mean",
    "within_gprev/mi/vital/health", "within_gprev/mi/dist/threat",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="runs/abstraction_probe/vq")
    p.add_argument("--out", default="runs/abstraction_probe/summary")
    a = p.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = {}
    for m in sorted(root.glob("*/metrics.json")):
        cfg = re.sub(r"_s\d+$", "", m.parent.name)
        groups.setdefault(cfg, []).append(m.parent)
    summary = {}
    for cfg, dirs in groups.items():
        ms = [json.loads((d / "metrics.json").read_text()) for d in dirs]
        row = {"n_seeds": len(ms)}
        for k in KEYS:
            vals = [m[k] for m in ms if k in m and m[k] is not None]
            if vals:
                row[k] = (float(np.mean(vals)), float(np.std(vals)))
        codes = [np.load(d / "test_codes.npy") for d in dirs]
        aris = [adjusted_rand_score(x, y) for x, y in itertools.combinations(codes, 2)]
        if aris:
            row["ari_across_seeds"] = (float(np.mean(aris)), float(np.std(aris)))
        row["best_steps"] = [m.get("best_step") for m in ms]
        summary[cfg] = row
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    def fmt(r, k, nd=3):
        if k not in r:
            return "-"
        mu, sd = r[k]
        return f"{mu:.{nd}f}±{sd:.{nd}f}"

    tables = {
        "prediction": ["test/ce", "test/top1_acc", "test/ece", "test/tau_mae_log", "test/death_auroc",
                       "test/bce", "test/event_auroc_macro"],
        "discounted": ["test/r2_mean", "test/r2_mean_g0.9", "test/r2_death_g0.9",
                       "test/r2_mean_g0.98", "test/r2_death_g0.98",
                       "test/r2_mean_g0.995", "test/r2_death_g0.995"],
        "within_c_vitals": ["within_c/mi/vital/health", "within_c/mi/vital/food",
                            "within_c/mi/vital/drink", "within_c/mi/vital/energy",
                            "within_c/mi/dist/threat", "within_c/mi/nearest_entity"],
        "codebook": ["codebook/perplexity", "codebook/active_codes", "mask/outdeg_mean_used", "ari_across_seeds"],
        "global_nmi": ["nmi/progress/c_id", "nmi/progress/num_unlocked", "nmi/progress/g_prev_id",
                       "nmi/condition_mean", "nmi/vital/health", "nmi/vital/food", "nmi/vital/drink",
                       "nmi/vital/energy", "nmi/dist/threat", "nmi/nearest_entity",
                       "nmi/inv/pickaxe_tier", "nmi/night"],
        "within_group": ["within_c/code_entropy", "within_c/mi/condition_mean", "within_c/mi/vital/health",
                         "within_c/mi/dist/threat", "within_c/mi/nearest_entity",
                         "within_gprev/code_entropy", "within_gprev/mi/condition_mean",
                         "within_gprev/mi/vital/health", "within_gprev/mi/dist/threat"],
    }
    lines = []
    for title, keys in tables.items():
        lines.append(f"## {title}\n")
        lines.append("| config | " + " | ".join(k.split("/", 1)[-1] for k in keys) + " |")
        lines.append("|---" * (len(keys) + 1) + "|")
        for cfg in sorted(summary):
            r = summary[cfg]
            lines.append(f"| {cfg} | " + " | ".join(fmt(r, k) for k in keys) + " |")
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
