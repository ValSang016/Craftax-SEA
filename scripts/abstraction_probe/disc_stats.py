"""Train-split mean/std of the discounted future-event targets (dual VQ far head).

Same computation as ``craftax.abstraction_probe.data.add_discounted`` without
loading observations; used to standardise online targets when the dual VQ is
trained together with the HRL selector.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from craftax.abstraction_probe.data import SPLIT_SEED

data_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "/data/craftax/abstraction_probe/ppo_rnn_flat_s0_5M")
gammas = (0.98, 0.995)
ev, de, ep = [], [], []
for shard in sorted(p for p in data_dir.glob("shard_*.npz") if "_labels" not in p.name):
    d = np.load(shard)
    ev.append(d["events"]); de.append(d["death"]); ep.append(d["episode_id"])
events, death, episode = np.concatenate(ev), np.concatenate(de), np.concatenate(ep)
episodes = np.unique(episode)
perm = np.random.default_rng(SPLIT_SEED).permutation(episodes)
train_eps = set(perm[: int(0.8 * len(perm))].tolist())
train = np.isin(episode, list(train_eps))
e = np.concatenate([events, death[:, None]], -1).astype(np.float64)
bounds = np.flatnonzero(np.diff(episode)) + 1
starts, ends = np.concatenate([[0], bounds]), np.concatenate([bounds, [len(episode)]])
blocks = []
for g in gammas:
    F = np.empty_like(e)
    for a, b in zip(starts, ends):
        F[a:b] = lfilter([1.0], [1.0, -g], e[a:b][::-1], axis=0)[::-1]
    blocks.append(F)
F = np.concatenate(blocks, -1)
out = {"gammas": gammas, "mean": F[train].mean(0).tolist(), "std": (F[train].std(0) + 1e-6).tolist()}
path = Path("artifacts/abstraction_probe/vq/disc_stats.json")
path.write_text(json.dumps(out))
print(path, len(out["mean"]))
