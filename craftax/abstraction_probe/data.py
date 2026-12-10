"""Load collected shards + labels and split by episode (8/1/1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

SPLIT_SEED = 12345  # fixed across all runs so test rows are shared (ARI)

TRAIN_FIELDS = ("achievements",)
LIGHT_COL = 1343
LABEL_FIELDS = ("seg_y", "seg_y_valid", "seg_tau", "seg_tau_valid", "g_prev",
                "win_y", "win_tau", "win_death", "win_valid")
ANALYSIS_FIELDS = ("vitals", "inventory", "distances", "light_level",
                   "is_sleeping", "events", "step", "death")


def load_dataset(data_dir, cap=50, window=300, with_hidden=False):
    data_dir = Path(data_dir)
    shards = sorted(p for p in data_dir.glob("shard_*.npz") if "_labels" not in p.name)
    out = {}
    for shard in shards:
        d = np.load(shard)
        lab = np.load(shard.with_name(shard.stem + f"_labels_cap{cap}_H{window}.npz"))
        fields = TRAIN_FIELDS + ANALYSIS_FIELDS + ("episode_id",)
        if with_hidden:
            fields = fields + ("hidden",)
        for k in fields:
            out.setdefault(k, []).append(d[k])
        # Compact obs: every column except light is a multiple of 0.1.
        obs = d["obs"]
        u8 = np.empty(obs.shape, np.uint8)
        for s in range(0, len(obs), 65536):
            u8[s:s + 65536] = np.rint(obs[s:s + 65536].astype(np.float32) * 10)
        out.setdefault("obs_u8", []).append(u8)
        out.setdefault("obs_light", []).append(obs[:, LIGHT_COL].copy())
        for k in LABEL_FIELDS:
            out.setdefault(k, []).append(lab[k])
    data = {k: np.concatenate(v) for k, v in out.items()}
    episodes = np.unique(data["episode_id"])
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(episodes)
    n_train, n_val = int(0.8 * len(perm)), int(0.1 * len(perm))
    split_of = {}
    for i, e in enumerate(perm):
        split_of[e] = 0 if i < n_train else (1 if i < n_train + n_val else 2)
    lookup = np.vectorize(split_of.get)
    data["split"] = lookup(data["episode_id"]).astype(np.int8)
    return data


def add_discounted(data, gammas):
    """Discounted future event counts F_g(t) = sum_{u>=t} g^(u-t) e_u.

    e_u = [22 achievement events, death] of transition u.  Every episode ends
    by death, so the sums are exact (no censoring).  Each of the 23*G
    dimensions is standardised with train-split statistics.
    """
    from scipy.signal import lfilter

    e = np.concatenate([data["events"], data["death"][:, None]], -1).astype(np.float64)
    ep = data["episode_id"]
    bounds = np.flatnonzero(np.diff(ep)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(ep)]])
    blocks = []
    for g in gammas:
        F = np.empty_like(e)
        for a, b in zip(starts, ends):
            F[a:b] = lfilter([1.0], [1.0, -g], e[a:b][::-1], axis=0)[::-1]
        blocks.append(F)
    F = np.concatenate(blocks, -1)
    train = data["split"] == 0
    mean = F[train].mean(0)
    std = F[train].std(0) + 1e-6
    data["disc"] = ((F - mean) / std).astype(np.float16)
    data["disc_valid"] = np.ones(len(F), bool)
    return {"mean": mean, "std": std}
