"""Stage 2: do the near / far context codes narrow the goal candidates beyond
what the precondition graph already gives?

Graph mask G(s): achievement a is allowed iff its resource preconditions
(inventory / tools / sleeping; location conditions are dropped because the
agent can walk there) hold in s.  death / none are always allowed.

Models of the next event, fitted on half of the test episodes and scored on the
other half (codes exist only for test rows):

    prior                 p(y)
    graph                 p(y) restricted to G(s)
    graph + near          a_y + B[near, y]           restricted to G(s)
    graph + far           a_y + C[far, y]            restricted to G(s)
    graph + near + far    a_y + B[near, y] + C[far, y] restricted to G(s)
    near + far (no graph) a_y + B[near, y] + C[far, y]

"Restricted" = disallowed classes get a logit offset of log(1e-3).
Reported: CE, the mean size of the smallest candidate set that holds 95% of
the predicted mass, and how often the true next event is in the top 1 / 3.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

from craftax.abstraction_probe.config import ACHIEVEMENT_NAMES, INVENTORY_NAMES, SEGMENT_CLASS_NAMES
from craftax.abstraction_probe.data import load_dataset

ROOT = Path("runs/abstraction_probe/vq")
OUT = Path("runs/abstraction_probe/summary")
OFF = np.log(1e-3)
RESOURCE = {
    "place_table": [("wood", 2)], "make_wood_pickaxe": [("wood", 1)], "make_wood_sword": [("wood", 1)],
    "place_plant": [("sapling", 1)], "collect_stone": [("wood_pickaxe", 1)], "place_stone": [("stone", 1)],
    "make_stone_pickaxe": [("wood", 1), ("stone", 1)], "make_stone_sword": [("wood", 1), ("stone", 1)],
    "place_furnace": [("stone", 1)], "collect_coal": [("wood_pickaxe", 1)],
    "collect_iron": [("stone_pickaxe", 1)], "collect_diamond": [("iron_pickaxe", 1)],
    "make_iron_pickaxe": [("wood", 1), ("stone", 1), ("coal", 1), ("iron", 1)],
    "make_iron_sword": [("wood", 1), ("stone", 1), ("coal", 1), ("iron", 1)],
}
SURVIVAL = ("collect_drink", "eat_cow", "wake_up", "defeat_zombie", "death")


def graph_mask(data, rows):
    inv = np.rint(data["inventory"][rows].astype(np.float32))
    m = np.ones((len(rows), len(SEGMENT_CLASS_NAMES)), bool)
    for a, name in enumerate(ACHIEVEMENT_NAMES):
        for item, k in RESOURCE.get(name, []):
            m[:, a] &= inv[:, INVENTORY_NAMES.index(item)] >= k
    m[:, ACHIEVEMENT_NAMES.index("wake_up")] &= data["is_sleeping"][rows].astype(bool)
    return m


def fit(n, f, pat, offs, y, Kn, Kf, use_n, use_f):
    """Multinomial logit a + B[n] + C[f] + offset[pattern]; counts aggregated per cell."""
    Y = y.shape[1]
    cell = (n * Kf + f) * len(offs) + pat
    uniq, inv = np.unique(cell, return_inverse=True)
    c = np.zeros((len(uniq), Y)); np.add.at(c, inv, y)
    cn, cf, cp = uniq // len(offs) // Kf, uniq // len(offs) % Kf, uniq % len(offs)
    tot = c.sum(-1, keepdims=True)

    def logits(w):
        a, B, C = w[:Y], w[Y:Y + Kn * Y].reshape(Kn, Y), w[Y + Kn * Y:].reshape(Kf, Y)
        return a + use_n * B[cn] + use_f * C[cf] + offs[cp]

    def nll(w):
        lp = log_softmax(logits(w), -1)
        g = np.exp(lp) * tot - c
        gB = np.zeros((Kn, Y)); np.add.at(gB, cn, g)
        gC = np.zeros((Kf, Y)); np.add.at(gC, cf, g)
        grad = np.concatenate([g.sum(0), use_n * gB.ravel(), use_f * gC.ravel()]) + 1e-3 * w
        return (-(c * lp).sum() + 0.5e-3 * (w ** 2).sum()) / c.sum(), grad / c.sum()

    w = minimize(nll, np.zeros(Y + Kn * Y + Kf * Y), jac=True, method="L-BFGS-B", options={"maxiter": 3000}).x
    a, B, C = w[:Y], w[Y:Y + Kn * Y].reshape(Kn, Y), w[Y + Kn * Y:].reshape(Kf, Y)
    return lambda n_, f_, off_: log_softmax(a + use_n * B[n_] + use_f * C[f_] + off_, -1)


def score(lp, y):
    p = np.exp(lp)
    order = np.argsort(-p, -1)
    ps = np.take_along_axis(p, order, -1)
    ys = np.take_along_axis(y, order, -1)
    size = (np.cumsum(ps, -1) < 0.95).sum(-1) + 1
    inside = np.arange(p.shape[1])[None] < size[:, None]
    return {"ce": float(-(y * lp).sum(-1).mean()), "set95_size": float(size.mean()),
            "set95_coverage": float((ys * inside).sum(-1).mean()),
            "top1": float(ys[:, 0].mean()), "top3": float(ys[:, :3].sum(-1).mean())}


def main():
    data = load_dataset("/data/craftax/abstraction_probe/ppo_rnn_flat_s0_5M", 50, 300)
    test = np.flatnonzero(data["split"] == 2)
    valid = data["seg_y_valid"][test]
    y_all = data["seg_y"][test].astype(np.float64)
    G = graph_mask(data, test)
    hp = np.rint(data["vitals"][test][:, 0].astype(np.float32))
    half = np.arange(len(test)) >= len(test) // 2
    pats, pat = np.unique(G, axis=0, return_inverse=True)
    pat = pat.ravel()
    offs_g = np.where(pats, 0.0, OFF)
    offs_0 = np.zeros_like(offs_g)
    ya = y_all[valid][:, :22]
    print(f"graph mask: mean allowed achievements {G[valid][:, :22].sum(1).mean():.2f} / 22, "
          f"true next event allowed {((ya * G[valid][:, :22]).sum() / ya.sum()):.4f}, patterns {len(pats)}", flush=True)
    specs = {"prior": (0, 0, offs_0), "graph": (0, 0, offs_g), "graph+near": (1, 0, offs_g),
             "graph+far": (0, 1, offs_g), "graph+near+far": (1, 1, offs_g), "near+far": (1, 1, offs_0),
             "near": (1, 0, offs_0)}
    report = {}
    pattern = sys.argv[1] if len(sys.argv) > 1 else "dual_ind_Kf8_K8_d16_s*"
    for d in sorted(ROOT.glob(pattern)):
        n = np.load(d / "test_codes_near.npy").astype(int)
        f = np.load(d / "test_codes_far.npy").astype(int)
        Kn, Kf = int(n.max()) + 1, int(f.max()) + 1
        res = {k: {} for k in specs}
        surv = {k: {e: [0.0, 0.0] for e in SURVIVAL} for k in specs}
        low = {k: [0.0, 0.0] for k in specs}
        for fold in (False, True):
            tr, te = valid & (half == fold), valid & (half != fold)
            for name, (un, uf, offs) in specs.items():
                model = fit(n[tr], f[tr], pat[tr], offs, y_all[tr], Kn, Kf, un, uf)
                lp = model(n[te], f[te], offs[pat[te]])
                for k, v in score(lp, y_all[te]).items():
                    res[name][k] = res[name].get(k, 0.0) + v / 2
                rank = (-lp).argsort(-1).argsort(-1)
                for e in SURVIVAL:
                    j = SEGMENT_CLASS_NAMES.index(e)
                    w = y_all[te][:, j]
                    surv[name][e][0] += float((w * (rank[:, j] < 2)).sum()); surv[name][e][1] += float(w.sum())
                lo = hp[te] <= 3
                low[name][0] += float(-(y_all[te][lo] * lp[lo]).sum()); low[name][1] += float(lo.sum())
        for name in specs:
            res[name]["top2_recall"] = {e: s[0] / max(s[1], 1) for e, s in surv[name].items()}
            res[name]["ce_low_hp"] = low[name][0] / max(low[name][1], 1)
        report[d.name] = res
        print(d.name, flush=True)
        for name, r in res.items():
            print(f"  {name:16s} ce={r['ce']:.3f} set95={r['set95_size']:.2f} top1={r['top1']:.3f} top3={r['top3']:.3f} "
                  f"ce_lowHP={r['ce_low_hp']:.3f} | top2 recall " +
                  " ".join(f"{e}={v:.2f}" for e, v in r["top2_recall"].items()), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if len(sys.argv) < 2 else "_" + sys.argv[1].replace("*", "")
    (OUT / f"context_masks{tag}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
