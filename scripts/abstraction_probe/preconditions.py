"""Stage 1: mine AND-preconditions (directed hyperedges) of each achievement.

Head  = an achievement event on transition t.
Tail  = state conditions that hold in the pre-state s_t in (almost) every such
        transition: CraftaxGC-style predicates (inventory >= k, tools, adjacent
        block / mob), plus "near" (Manhattan <= 2, a superset of the game's 3x3
        crafting neighbourhood), sleeping, and "vital < 9" probes.

A condition q is kept for head h if P(q | h) >= NEC.  The tail is then reduced:
only the largest passing k of each inventory ladder, "near/x" dropped when
"adj/x" passes, and q dropped when another kept condition implies it
(P(q | q') >= NEC over all states).  The result is compared with the rules in
craftax_classic/game_logic.py.  Analysis only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from craftax.abstraction_probe.config import (
    ACHIEVEMENT_NAMES, DISTANCE_NAMES, INVENTORY_NAMES, VITAL_NAMES,
)

DATA = Path("/data/craftax/abstraction_probe/ppo_rnn_flat_s0_5M")
OUT = Path("runs/abstraction_probe/summary")
NEC = 0.995
ITEMS, TOOLS = INVENTORY_NAMES[:6], INVENTORY_NAMES[6:]

T, F = "near/crafting_table", "near/furnace"
TRUTH = {  # craftax_classic/game_logic.py; conditions not in our vocabulary are omitted
    "collect_wood": ["adj/tree"],
    "place_table": ["inv/wood>=2"],
    "eat_cow": ["adj/cow"],
    "collect_sapling": [],
    "collect_drink": ["adj/water"],
    "make_wood_pickaxe": ["inv/wood>=1", T],
    "make_wood_sword": ["inv/wood>=1", T],
    "place_plant": ["inv/sapling>=1"],
    "defeat_zombie": ["adj/zombie"],
    "collect_stone": ["adj/stone", "tool/wood_pickaxe"],
    "place_stone": ["inv/stone>=1"],
    "eat_plant": ["adj/ripe_plant"],
    "defeat_skeleton": ["adj/skeleton"],
    "make_stone_pickaxe": ["inv/wood>=1", "inv/stone>=1", T],
    "make_stone_sword": ["inv/wood>=1", "inv/stone>=1", T],
    "wake_up": ["sleeping"],
    "place_furnace": ["inv/stone>=1"],
    "collect_coal": ["adj/coal", "tool/wood_pickaxe"],
    "collect_iron": ["adj/iron", "tool/stone_pickaxe"],
    "collect_diamond": ["adj/diamond", "tool/iron_pickaxe"],
    "make_iron_pickaxe": ["inv/wood>=1", "inv/stone>=1", "inv/coal>=1", "inv/iron>=1", T, F],
    "make_iron_sword": ["inv/wood>=1", "inv/stone>=1", "inv/coal>=1", "inv/iron>=1", T, F],
}


def predicates(d):
    inv = np.rint(d["inventory"].astype(np.float32)).astype(np.int16)
    dist = d["distances"]
    vit = np.rint(d["vitals"].astype(np.float32)).astype(np.int16)
    cols, names = [], []
    for i, n in enumerate(ITEMS):
        for k in range(1, 10):
            cols.append(inv[:, i] >= k); names.append(f"inv/{n}>={k}")
    for i, n in enumerate(TOOLS):
        cols.append(inv[:, 6 + i] >= 1); names.append(f"tool/{n}")
    for i, n in enumerate(DISTANCE_NAMES):
        cols.append(dist[:, i] == 1); names.append(f"adj/{n}")
    for n in ("crafting_table", "furnace"):
        cols.append(dist[:, DISTANCE_NAMES.index(n)] <= 2); names.append(f"near/{n}")
    cols.append(d["is_sleeping"].astype(bool)); names.append("sleeping")
    for i, n in enumerate(VITAL_NAMES):
        cols.append(vit[:, i] < 9); names.append(f"vital/{n}<9")
    return np.stack(cols, 1), names


def reduce_tail(passing, names, implies):
    keep = set(passing)
    for item in ITEMS:                                   # largest k of each ladder
        ks = sorted(int(names[i].split(">=")[1]) for i in keep if names[i].startswith(f"inv/{item}>="))
        for i in list(keep):
            if names[i].startswith(f"inv/{item}>=") and int(names[i].split(">=")[1]) != ks[-1]:
                keep.discard(i)
    idx = {n: i for i, n in enumerate(names)}
    for n in ("crafting_table", "furnace"):
        if idx[f"adj/{n}"] in keep:
            keep.discard(idx[f"near/{n}"])
    for q in sorted(keep):                               # implied by another kept condition
        if any(q2 != q and implies[q2, q] and not implies[q, q2] for q2 in keep):
            keep.discard(q)
    return sorted(keep)


def main():
    shards = sorted(p for p in DATA.glob("shard_*.npz") if "_labels" not in p.name)
    co = joint = count = ev_n = None
    n_rows = 0
    for shard in shards:
        d = np.load(shard)
        P, names = predicates(d)
        ev = d["events"].astype(bool)
        Pf = P.astype(np.float64)
        if co is None:
            Q = P.shape[1]
            co, joint = np.zeros((ev.shape[1], Q)), np.zeros((Q, Q))
            count, ev_n = np.zeros(Q), np.zeros(ev.shape[1])
        co += ev.astype(np.float64).T @ Pf               # events with q true in the pre-state
        ev_n += ev.sum(0)
        for s in range(0, len(Pf), 200_000):
            joint += Pf[s:s + 200_000].T @ Pf[s:s + 200_000]
        count += Pf.sum(0); n_rows += len(P)
    base = count / n_rows
    nec = co / np.maximum(ev_n[:, None], 1)
    implies = joint / np.maximum(count[:, None], 1) >= NEC   # implies[a, b]: a true -> b true
    vital = np.array([n.startswith("vital/") for n in names])
    report = {}
    tp = fn = fp = 0
    print(f"rows={n_rows}  necessity threshold={NEC}")
    for a, h in enumerate(ACHIEVEMENT_NAMES):
        if ev_n[a] < 50:
            report[h] = {"events": int(ev_n[a]), "skipped": "fewer than 50 events"}
            print(f"{h:20s} n={int(ev_n[a]):7d}  (too few events)")
            continue
        passing = [q for q in range(len(names)) if nec[a, q] >= NEC and base[q] < NEC]
        tail = reduce_tail([q for q in passing if not vital[q]], names, implies)
        mined = [names[q] for q in tail]
        truth = TRUTH[h]
        hit = [t for t in truth if t in mined]
        miss = [t for t in truth if t not in mined]
        extra = [m for m in mined if m not in truth]
        tp += len(hit); fn += len(miss); fp += len(extra)
        vit = {names[q]: round(float(nec[a, q]), 3) for q in np.flatnonzero(vital)}
        report[h] = {"events": int(ev_n[a]), "mined": mined, "truth": truth, "missing": miss, "extra": extra,
                     "necessity": {n: float(nec[a, names.index(n)]) for n in set(mined + truth)},
                     "base_rate": {n: float(base[names.index(n)]) for n in set(mined + truth)},
                     "vital_necessity": vit}
        flag = "OK " if not miss and not extra else "DIFF"
        print(f"{flag} {h:20s} n={int(ev_n[a]):7d}  mined={mined}")
        if miss:
            print("      missing: " + ", ".join(f"{m} (P={nec[a, names.index(m)]:.3f})" for m in miss))
        if extra:
            print("      extra:   " + ", ".join(f"{m} (P={nec[a, names.index(m)]:.3f}, base={base[names.index(m)]:.3f})" for m in extra))
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    print(f"conditions: correct={tp} missing={fn} extra={fp}  precision={prec:.3f} recall={rec:.3f}")
    print("vital probes: P(vital < 9 | event) for survival events (state base rate in brackets)")
    for h in ("collect_drink", "eat_cow", "eat_plant", "wake_up", "defeat_zombie", "collect_wood"):
        if "vital_necessity" in report[h]:
            print(f"  {h:16s} " + "  ".join(
                f"{n.split('/')[1]} {v:.3f} [{base[names.index(n)]:.3f}]" for n, v in report[h]["vital_necessity"].items()))
    report["_summary"] = {"correct": tp, "missing": fn, "extra": fp, "precision": prec, "recall": rec,
                          "threshold": NEC, "rows": n_rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "preconditions.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
