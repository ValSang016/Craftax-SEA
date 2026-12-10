"""CraftaxGC-style state predicates on the collected flat-PPO data.

Compares two node vocabularies for a goal graph:
  * the 22 Craftax-Classic achievements (events), and
  * CraftaxGC Classic conditions (Matthews et al., 2026), with the four
    directions merged: inventory item >= 1 (6), tools (6), adjacent block (11),
    adjacent mob (4) = 27 "coarse" nodes; plus inventory counts 2..9 (48) for a
    75-node "fine" set.  Grass / path / sand / out-of-bounds adjacency is left
    out (not stored in the dataset, and trivially true almost everywhere).

Analysis only: nothing here is used as a model input or label.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from craftax.abstraction_probe.config import ACHIEVEMENT_NAMES, DISTANCE_NAMES, INVENTORY_NAMES

DATA = Path("/data/craftax/abstraction_probe/ppo_rnn_flat_s0_5M")
OUT = Path("runs/abstraction_probe/summary")
ITEMS, TOOLS = INVENTORY_NAMES[:6], INVENTORY_NAMES[6:]


def predicates(inv, dist):
    cols, names = [], []
    for i, n in enumerate(ITEMS):
        cols.append(inv[:, i] >= 1); names.append(f"inv/{n}>=1")
    for i, n in enumerate(TOOLS):
        cols.append(inv[:, 6 + i] >= 1); names.append(f"tool/{n}")
    for i, n in enumerate(DISTANCE_NAMES):
        cols.append(dist[:, i] == 1); names.append(f"adj/{n}")
    n_coarse = len(names)
    for i, n in enumerate(ITEMS):
        for k in range(2, 10):
            cols.append(inv[:, i] >= k); names.append(f"inv/{n}>={k}")
    return np.stack(cols, 1), names, n_coarse


def gaps(rows, T):
    """Segment lengths between consecutive marked rows of one episode."""
    if len(rows) == 0:
        return np.array([T])
    return np.diff(np.concatenate([[-1], rows]))


def pct(x):
    x = np.asarray(x)
    return {f"p{q}": float(np.percentile(x, q)) for q in (50, 90, 99)} | {"mean": float(x.mean())}


def main():
    shards = sorted(p for p in DATA.glob("shard_*.npz") if "_labels" not in p.name)
    stats = {k: {"per_ep": [], "distinct": [], "gap": [], "novel_per_ep": [], "novel_gap": []}
             for k in ("achievement", "gc_coarse", "gc_fine")}
    true_rows = ever = first_sum = None
    first_steps = []
    n_rows = n_eps = 0
    names = n_coarse = None
    for shard in shards:
        d = np.load(shard)
        inv = np.rint(d["inventory"].astype(np.float32)).astype(np.int16)
        P, names, n_coarse = predicates(inv, d["distances"])
        ev = d["events"].astype(bool)
        off = d["episode_offsets"]
        if true_rows is None:
            true_rows = np.zeros(P.shape[1]); ever = np.zeros(P.shape[1])
        true_rows += P.sum(0); n_rows += len(P)
        for a, b in zip(off[:-1], off[1:]):
            p, e, T = P[a:b], ev[a:b], b - a
            onset = np.concatenate([p[:1], p[1:] & ~p[:-1]], 0)       # false -> true
            ever += p.any(0); n_eps += 1
            fs = np.where(p.any(0), p.argmax(0), -1)
            first_steps.append(fs)
            for key, m in (("achievement", e), ("gc_coarse", onset[:, :n_coarse]), ("gc_fine", onset)):
                s = stats[key]
                s["per_ep"].append(int(m.sum()))
                s["distinct"].append(int(m.any(0).sum()))
                s["gap"].append(gaps(np.flatnonzero(m.any(1)), T))
                novel = m & (np.cumsum(m, 0) == 1)                    # first time this episode
                s["novel_per_ep"].append(int(novel.sum()))
                s["novel_gap"].append(gaps(np.flatnonzero(novel.any(1)), T))
    first_steps = np.stack(first_steps).astype(float)
    first_steps[first_steps < 0] = np.nan
    report = {"rows": n_rows, "episodes": n_eps, "mean_episode_len": n_rows / n_eps, "vocab": {}}
    for key, s in stats.items():
        report["vocab"][key] = {
            "nodes": {"achievement": len(ACHIEVEMENT_NAMES), "gc_coarse": n_coarse, "gc_fine": len(names)}[key],
            "events_per_episode": float(np.mean(s["per_ep"])),
            "distinct_nodes_per_episode": float(np.mean(s["distinct"])),
            "gap_between_events": pct(np.concatenate(s["gap"])),
            "first_time_events_per_episode": float(np.mean(s["novel_per_ep"])),
            "gap_between_first_time_events": pct(np.concatenate(s["novel_gap"])),
        }
    report["predicates"] = [
        {"name": n, "state_share": float(true_rows[i] / n_rows), "episode_share": float(ever[i] / n_eps),
         "median_first_step": None if np.all(np.isnan(first_steps[:, i])) else float(np.nanmedian(first_steps[:, i]))}
        for i, n in enumerate(names)]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gc_nodes.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "predicates"}, indent=1))
    print(f"{'predicate':28s} {'states':>7s} {'episodes':>8s} {'first step (median)':>20s}")
    order = sorted(report["predicates"][:n_coarse],
                   key=lambda r: (r["median_first_step"] is None, r["median_first_step"] or 0))
    for r in order:
        ms = "-" if r["median_first_step"] is None else f"{r['median_first_step']:.0f}"
        print(f"{r['name']:28s} {r['state_share']:7.3f} {r['episode_share']:8.3f} {ms:>20s}")
    print("inventory count ladders (share of episodes reaching >= k, k = 1..9):")
    by = {r["name"]: r for r in report["predicates"]}
    for n in ITEMS:
        print(f"  {n:8s} " + " ".join(f"{by[f'inv/{n}>={k}']['episode_share']:.2f}" for k in range(1, 10)))


if __name__ == "__main__":
    main()
