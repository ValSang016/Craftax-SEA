"""Summarise two-codebook (near / far) runs: separation, prediction, stability."""

from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score

ROOT = Path("runs/abstraction_probe/vq")
OUT = Path("runs/abstraction_probe/summary")

COLS = [
    ("test/near/ce", "near CE"), ("test/near/death_auroc", "death AUROC"),
    ("test/far/r2_mean_g0.98", "far R2 .98"), ("test/far/r2_mean_g0.995", "far R2 .995"),
    ("near/codebook/perplexity", "ppl near"), ("far/codebook/perplexity", "ppl far"),
    ("joint/combos_used_0.1pct", "combos≥0.1%"), ("cross/nmi_near_far", "NMI(near;far)"),
]
SEP = [
    ("within_c/mi/vital/health", "HP"), ("within_c/mi/vital/energy", "energy"),
    ("within_c/mi/vital/drink", "drink"), ("within_c/mi/dist/threat", "threat"),
    ("within_c/mi/nearest_entity", "entity"),
]


def main():
    groups = {}
    for m in sorted(ROOT.glob("dual_*/metrics.json")):
        groups.setdefault(re.sub(r"_s\d+$", "", m.parent.name), []).append(m.parent)
    lines = ["## dual: prediction / codebook", "",
             "| config | " + " | ".join(c[1] for c in COLS) + " | ARI near | ARI far |",
             "|---" * (len(COLS) + 3) + "|"]
    sep_lines = ["## dual: within-c MI (code; variable), nats, permutation-corrected", "",
                 "| config | code | " + " | ".join(s[1] for s in SEP) + " |",
                 "|---" * (len(SEP) + 2) + "|"]
    for cfg, dirs in groups.items():
        ms = [json.loads((d / "metrics.json").read_text()) for d in dirs]

        def f(k, nd=3):
            v = [m[k] for m in ms if k in m]
            return f"{np.mean(v):.{nd}f}±{np.std(v):.{nd}f}" if v else "-"

        aris = []
        for which in ("near", "far"):
            codes = [np.load(d / f"test_codes_{which}.npy") for d in dirs]
            a = [adjusted_rand_score(x, y) for x, y in itertools.combinations(codes, 2)]
            aris.append(f"{np.mean(a):.2f}" if a else "-")
        lines.append(f"| {cfg} (n={len(ms)}) | " + " | ".join(f(k) for k, _ in COLS) + f" | {aris[0]} | {aris[1]} |")
        for which in ("near", "far", "joint"):
            sep_lines.append(f"| {cfg} | {which} | " + " | ".join(f(f'{which}/{k}') for k, _ in SEP) + " |")
    text = "\n".join(lines + [""] + sep_lines)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary_dual.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
