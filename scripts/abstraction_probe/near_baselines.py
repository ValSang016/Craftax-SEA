"""Stage 2b.

(1) Is the near VQ code an abstraction, or a re-encoding of "what is nearby"?
    The near slot of the stage-2 model is filled with
      vq         the learned near code (K=8)
      nearest    rule: nearest key entity within 4 steps (or none)
      adjacent   rule: set of entities at distance 1 (patterns >= 0.1% kept,
                 the rest pooled into one "other" class)
    and scored with the graph mask and the far code, exactly as in stage 2.

(2) Can the far codes that all mean "healthy" be pooled?  Far codes are merged
    bottom-up (Ward) on the target they were trained for: the standardised
    discounted future events F (gamma 0.98, 0.995).  A merge costs the
    explained variance of F it destroys; the curve shows how many groups F
    actually needs.  The merged far code is then scored in the stage-2 model.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from craftax.abstraction_probe import analysis as A
from craftax.abstraction_probe.config import DISTANCE_NAMES
from craftax.abstraction_probe.data import add_discounted, load_dataset
from scripts.abstraction_probe.context_masks import OFF, fit, graph_mask, score

ROOT = Path("runs/abstraction_probe/vq")
OUT = Path("runs/abstraction_probe/summary")


def adjacency_pattern(dist, min_share=0.001):
    bits = (dist == 1).astype(np.int64) @ (1 << np.arange(dist.shape[1]))
    vals, inv, cnt = np.unique(bits, return_inverse=True, return_counts=True)
    keep = cnt / len(bits) >= min_share
    ids = np.full(len(vals), keep.sum())
    ids[keep] = np.arange(keep.sum())
    return ids[inv.ravel()], vals[keep]


def ward(codes, F, K):
    """Greedy Ward merges of K codes on targets F; returns [(k, groups, R2)]."""
    n = np.bincount(codes, minlength=K).astype(float)
    s = np.zeros((K, F.shape[1])); np.add.at(s, codes, F)
    groups = [[k] for k in range(K) if n[k] > 0]
    gn = [n[g[0]] for g in groups]
    gm = [s[g[0]] / n[g[0]] for g in groups]
    mu = F.mean(0)
    tot = ((F - mu) ** 2).sum()
    between = lambda: sum(c * ((m - mu) ** 2).sum() for c, m in zip(gn, gm))
    path = [(len(groups), [list(g) for g in groups], between() / tot)]
    while len(groups) > 1:
        best = None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                cost = gn[i] * gn[j] / (gn[i] + gn[j]) * ((gm[i] - gm[j]) ** 2).sum()
                if best is None or cost < best[0]:
                    best = (cost, i, j)
        _, i, j = best
        gm[i] = (gn[i] * gm[i] + gn[j] * gm[j]) / (gn[i] + gn[j]); gn[i] += gn[j]
        groups[i] = groups[i] + groups[j]
        del groups[j], gn[j], gm[j]
        path.append((len(groups), [list(g) for g in groups], between() / tot))
    return path


def stage2(n, f, pat, offs_g, y, valid, half):
    Kn, Kf = int(n.max()) + 1, int(f.max()) + 1
    out = {}
    for fold in (False, True):
        tr, te = valid & (half == fold), valid & (half != fold)
        model = fit(n[tr], f[tr], pat[tr], offs_g, y[tr], Kn, Kf, 1, 1)
        for k, v in score(model(n[te], f[te], offs_g[pat[te]]), y[te]).items():
            out[k] = out.get(k, 0.0) + v / 2
    return out


def main():
    data = load_dataset("/data/craftax/abstraction_probe/ppo_rnn_flat_s0_5M", 50, 300)
    add_discounted(data, (0.98, 0.995))
    test = np.flatnonzero(data["split"] == 2)
    valid = data["seg_y_valid"][test]
    y = data["seg_y"][test].astype(np.float64)
    half = np.arange(len(test)) >= len(test) // 2
    G = graph_mask(data, test)
    pats, pat = np.unique(G, axis=0, return_inverse=True)
    pat = pat.ravel()
    offs_g = np.where(pats, 0.0, OFF)
    F = data["disc"][test].astype(np.float64)
    var = A.build_variables(data, test)
    nearest = var["nearest_entity"].astype(int)
    adj, adj_vals = adjacency_pattern(data["distances"][test])
    hp = data["vitals"][test][:, 0].astype(np.float32)
    en = data["vitals"][test][:, 3].astype(np.float32)
    sl = data["is_sleeping"][test].astype(bool)
    print(f"classes: nearest={nearest.max() + 1} adjacent={adj.max() + 1} "
          f"(patterns kept {len(adj_vals)}, rows pooled {(adj == adj.max()).mean():.3f})", flush=True)
    report = {}
    for d in sorted(ROOT.glob("dual_ind_Kf8_K8_d16_s*")):
        vq_n = np.load(d / "test_codes_near.npy").astype(int)
        vq_f = np.load(d / "test_codes_far.npy").astype(int)
        r = {"near_slot": {}}
        for name, near in (("vq", vq_n), ("nearest", nearest), ("adjacent", adj),
                           ("vq+nearest", vq_n * (nearest.max() + 1) + nearest)):
            r["near_slot"][name] = stage2(near, vq_f, pat, offs_g, y, valid, half)
            m = r["near_slot"][name]
            print(f"{d.name} near={name:10s} classes={near.max() + 1:3d} ce={m['ce']:.3f} "
                  f"set95={m['set95_size']:.2f} top1={m['top1']:.3f} top3={m['top3']:.3f}", flush=True)
        path = ward(vq_f, F, 8)
        r["far_merge"] = []
        for k, groups, r2 in path:
            desc = []
            for g in groups:
                m = np.isin(vq_f, g)
                desc.append({"codes": g, "share": float(m.mean()), "hp": float(hp[m].mean()),
                             "energy": float(en[m].mean()), "sleeping": float(sl[m].mean())})
            merged = np.zeros_like(vq_f)
            for gi, g in enumerate(groups):
                merged[np.isin(vq_f, g)] = gi
            m2 = stage2(vq_n, merged, pat, offs_g, y, valid, half)
            r["far_merge"].append({"k": k, "r2_F": r2, "groups": desc, "stage2": m2})
            print(f"{d.name} far k={k} R2(F)={r2:.4f} ce={m2['ce']:.3f} set95={m2['set95_size']:.2f} | " +
                  " ; ".join(f"{g['codes']} {g['share']:.2f} hp{g['hp']:.1f} en{g['energy']:.1f} sl{g['sleeping']:.2f}"
                             for g in sorted(desc, key=lambda x: x['hp'])), flush=True)
        report[d.name] = r
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "near_baselines_far_merge.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
