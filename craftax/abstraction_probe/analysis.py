"""Meaningfulness analysis of code assignments using analysis-only variables.

All variables here (vitals, distances, inventory, light) are used only to
*evaluate* codes; they never enter model inputs or targets.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mutual_info_score, normalized_mutual_info_score

from craftax.abstraction_probe.config import (
    ACHIEVEMENT_NAMES,
    DISTANCE_NAMES,
    NUM_ACHIEVEMENTS,
    SEGMENT_CLASS_NAMES,
    VITAL_NAMES,
)

KEY_ENTITIES = ("zombie", "skeleton", "arrow", "cow", "water", "tree", "stone",
                "coal", "iron", "lava", "crafting_table", "furnace")
DIST_BIN_NAMES = ("<=1", "2-4", "5-8", ">8/absent")


def dist_bin(d):
    d = d.astype(np.int64)
    return np.select([d <= 1, d <= 4, d <= 8], [0, 1, 2], 3)


def row_ids(x):
    """Integer id per distinct row."""
    _, inv = np.unique(np.ascontiguousarray(x).view(
        np.dtype((np.void, x.dtype.itemsize * x.shape[1]))), return_inverse=True)
    return inv.reshape(-1)


def build_variables(data, idx):
    """Discrete analysis variables for rows ``idx``."""
    v = {}
    vit = data["vitals"][idx]
    for i, n in enumerate(VITAL_NAMES):
        v[f"vital/{n}"] = vit[:, i].astype(np.int64)
    dist = data["distances"][idx]
    for n in KEY_ENTITIES:
        v[f"dist/{n}"] = dist_bin(dist[:, DISTANCE_NAMES.index(n)])
    threat = dist[:, [DISTANCE_NAMES.index(n) for n in ("zombie", "skeleton", "arrow")]].min(1)
    v["dist/threat"] = dist_bin(threat)
    key_cols = [DISTANCE_NAMES.index(n) for n in KEY_ENTITIES]
    kd = dist[:, key_cols].astype(np.int64)
    nearest = kd.argmin(1)
    v["nearest_entity"] = np.where(kd.min(1) <= 4, nearest, len(KEY_ENTITIES))
    inv = data["inventory"][idx].astype(np.int64)
    v["inv/pickaxe_tier"] = np.select([inv[:, 8] > 0, inv[:, 7] > 0, inv[:, 6] > 0], [3, 2, 1], 0)
    v["inv/sword_tier"] = np.select([inv[:, 11] > 0, inv[:, 10] > 0, inv[:, 9] > 0], [3, 2, 1], 0)
    for i, n in ((0, "wood"), (1, "stone")):
        v[f"inv/{n}"] = np.digitize(inv[:, i], [1, 3, 6])
    for i, n in ((2, "coal"), (3, "iron"), (5, "sapling")):
        v[f"inv/has_{n}"] = (inv[:, i] > 0).astype(np.int64)
    v["night"] = (data["light_level"][idx].astype(np.float32) < 0.5).astype(np.int64)
    v["sleeping"] = data["is_sleeping"][idx].astype(np.int64)
    c = data["achievements"][idx]
    v["progress/c_id"] = row_ids(c.astype(np.uint8))
    v["progress/num_unlocked"] = c.sum(1).astype(np.int64)
    v["progress/g_prev_id"] = row_ids(data["g_prev"][idx].astype(np.uint8))
    return v


CONDITION_KEYS = ("vital/health", "vital/food", "vital/drink", "vital/energy",
                  "dist/threat", "dist/cow", "dist/water", "dist/tree", "dist/stone",
                  "nearest_entity", "inv/pickaxe_tier", "inv/sword_tier", "inv/wood",
                  "night")
WITHIN_KEYS = ("vital/health", "vital/food", "vital/drink", "vital/energy",
               "dist/threat", "nearest_entity", "inv/pickaxe_tier", "night")


def entropy(labels):
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def global_mi(codes, variables):
    out = {}
    for k, x in variables.items():
        out[f"mi/{k}"] = mutual_info_score(x, codes)
        out[f"nmi/{k}"] = normalized_mutual_info_score(x, codes)
    out["mi/condition_mean"] = float(np.mean([out[f"mi/{k}"] for k in CONDITION_KEYS]))
    out["nmi/condition_mean"] = float(np.mean([out[f"nmi/{k}"] for k in CONDITION_KEYS]))
    return out


def within_group(codes, variables, group, prefix, min_size=200, seed=0):
    """Code entropy and bias-corrected MI(code; var) inside each group.

    The permutation baseline (codes shuffled within the group) is subtracted
    so small groups do not inflate MI.
    """
    rng = np.random.default_rng(seed)
    gids, counts = np.unique(group, return_counts=True)
    big = gids[counts >= min_size]
    weights, ent, mis = [], [], {k: [] for k in WITHIN_KEYS}
    for g in big:
        m = group == g
        cg = codes[m]
        weights.append(m.sum())
        ent.append(entropy(cg))
        perm = rng.permutation(cg)
        for k in WITHIN_KEYS:
            x = variables[k][m]
            mis[k].append(mutual_info_score(x, cg) - mutual_info_score(x, perm))
    if not weights:
        return {}
    w = np.array(weights, float) / np.sum(weights)
    out = {
        f"{prefix}/num_groups": len(big),
        f"{prefix}/coverage": float(np.sum(weights) / len(codes)),
        f"{prefix}/code_entropy": float(np.dot(w, ent)),
    }
    for k in WITHIN_KEYS:
        out[f"{prefix}/mi/{k}"] = float(np.dot(w, mis[k]))
    out[f"{prefix}/mi/condition_mean"] = float(np.mean([out[f"{prefix}/mi/{k}"] for k in WITHIN_KEYS]))
    return out


def codebook_stats(codes, num_codes, active_threshold=0.001):
    freq = np.bincount(codes, minlength=num_codes) / len(codes)
    nz = freq[freq > 0]
    return {
        "codebook/perplexity": float(np.exp(-(nz * np.log(nz)).sum())),
        "codebook/active_codes": int((freq >= active_threshold).sum()),
        "codebook/used_codes": int((freq > 0).sum()),
    }, freq


def code_summary(codes, data, idx, variables, seg_target, num_codes, mask_outdeg=None):
    """Per-code table rows (for wandb.Table and the final report)."""
    rows = []
    vit = data["vitals"][idx].astype(np.float32)
    inv = data["inventory"][idx].astype(np.float32)
    names_ent = KEY_ENTITIES + ("none",)
    y, yv = seg_target
    for k in range(num_codes):
        m = codes == k
        n = int(m.sum())
        if n == 0:
            continue
        row = {"code": k, "count": n, "freq": n / len(codes)}
        for i, vn in enumerate(VITAL_NAMES):
            row[f"{vn}_mean"] = float(vit[m, i].mean())
            row[f"{vn}_std"] = float(vit[m, i].std())
        ne = np.bincount(variables["nearest_entity"][m], minlength=len(names_ent)) / n
        top = np.argsort(-ne)[:3]
        row["nearest_entity_top3"] = ", ".join(f"{names_ent[j]}:{ne[j]:.2f}" for j in top)
        row["threat_<=4"] = float((variables["dist/threat"][m] <= 1).mean())
        row["night"] = float(variables["night"][m].mean())
        row["sleeping"] = float(variables["sleeping"][m].mean())
        row["wood_mean"] = float(inv[m, 0].mean())
        row["stone_mean"] = float(inv[m, 1].mean())
        row["pickaxe_tier_mean"] = float(variables["inv/pickaxe_tier"][m].mean())
        row["sword_tier_mean"] = float(variables["inv/sword_tier"][m].mean())
        row["num_unlocked_mean"] = float(variables["progress/num_unlocked"][m].mean())
        mv = m & yv
        if mv.any():
            dist = y[mv].astype(np.float32).sum(0)
            dist = dist / dist.sum()
            top = np.argsort(-dist)[:3]
            row["next_event_top3"] = ", ".join(
                f"{SEGMENT_CLASS_NAMES[j]}:{dist[j]:.2f}" for j in top)
        else:
            row["next_event_top3"] = ""
        if mask_outdeg is not None:
            row["mask_outdeg"] = int(mask_outdeg[k])
        rows.append(row)
    return rows


def mask_heatmap(mask, title):
    """mask: [K, 22] (or [K, 23, 22] averaged over rows) -> matplotlib figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = mask if mask.ndim == 2 else mask.mean(1)
    fig, ax = plt.subplots(figsize=(10, max(2.5, 0.3 * m.shape[0] + 1.5)))
    ax.imshow(m, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(NUM_ACHIEVEMENTS))
    ax.set_xticklabels(ACHIEVEMENT_NAMES, rotation=90, fontsize=7)
    ax.set_yticks(range(m.shape[0]))
    ax.set_ylabel("code")
    ax.set_title(title)
    fig.tight_layout()
    return fig
