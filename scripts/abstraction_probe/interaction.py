"""Do the near and far context codes interact when predicting the next event?

For each independent dual run, on the test split (episodes split in two halves:
fit on one, score on the other, then swap):

    marginal   p(y)
    near       p(y | near)
    far        p(y | far)
    additive   log p(y | near, far) = a_y + B[near, y] + C[far, y]   (no interaction)
    full       p(y | near, far)                                      (free table)

Interaction gain = CE(additive) - CE(full), in nats.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

from craftax.abstraction_probe.config import SEGMENT_CLASS_NAMES
from craftax.abstraction_probe.data import load_dataset

ROOT = Path("runs/abstraction_probe/vq")
OUT = Path("runs/abstraction_probe/summary")
ALPHA = 0.5  # additive smoothing for count tables


def counts(n, f, y, Kn, Kf):
    c = np.zeros((Kn, Kf, y.shape[1]))
    np.add.at(c, (n, f), y)
    return c


def table_logp(c, axes):
    """Smoothed log p(y | kept axes); summed-out axes are broadcast back."""
    s = c.sum(axis=axes, keepdims=True) + ALPHA
    return np.broadcast_to(np.log(s / s.sum(-1, keepdims=True)), c.shape)


def fit_additive(c):
    Kn, Kf, Y = c.shape

    def unpack(w):
        return w[:Y], w[Y:Y + Kn * Y].reshape(Kn, Y), w[Y + Kn * Y:].reshape(Kf, Y)

    def nll(w):
        a, B, C = unpack(w)
        lp = log_softmax(a + B[:, None, :] + C[None, :, :], -1)
        p = np.exp(lp)
        tot = c.sum(-1, keepdims=True)
        g = p * tot - c
        grad = np.concatenate([g.sum((0, 1)), g.sum(1).ravel(), g.sum(0).ravel()])
        reg = 1e-3 * w
        return (-(c * lp).sum() + 0.5e-3 * (w ** 2).sum()) / c.sum(), (grad + reg) / c.sum()

    w = minimize(nll, np.zeros(Y + Kn * Y + Kf * Y), jac=True, method="L-BFGS-B",
                 options={"maxiter": 2000}).x
    a, B, C = unpack(w)
    return log_softmax(a + B[:, None, :] + C[None, :, :], -1)


def ce(c, lp):
    return float(-(c * lp).sum() / c.sum())


def main():
    data = load_dataset("/data/craftax/abstraction_probe/ppo_rnn_flat_s0_5M", 50, 300)
    test = np.flatnonzero(data["split"] == 2)
    valid = data["seg_y_valid"][test]
    y = data["seg_y"][test].astype(np.float64)
    half = (np.arange(len(test)) >= len(test) // 2)
    report = {}
    for d in sorted(ROOT.glob("dual_ind_Kf*_s*")):
        n = np.load(d / "test_codes_near.npy").astype(int)
        f = np.load(d / "test_codes_far.npy").astype(int)
        Kn, Kf = n.max() + 1, f.max() + 1
        res = {k: 0.0 for k in ("marginal", "near", "far", "additive", "full")}
        for fold in (False, True):
            tr, te = valid & (half == fold), valid & (half != fold)
            ctr, cte = counts(n[tr], f[tr], y[tr], Kn, Kf), counts(n[te], f[te], y[te], Kn, Kf)
            res["marginal"] += ce(cte, table_logp(ctr, (0, 1))) / 2
            res["near"] += ce(cte, table_logp(ctr, (1,))) / 2
            res["far"] += ce(cte, table_logp(ctr, (0,))) / 2
            res["additive"] += ce(cte, fit_additive(ctr)) / 2
            res["full"] += ce(cte, table_logp(ctr, ())) / 2
        # where does the interaction live: fit both on all valid test rows
        c = counts(n[valid], f[valid], y[valid], Kn, Kf)
        la, lf = fit_additive(c), table_logp(c, ())
        cell_n = c.sum(-1)
        kl = (np.exp(lf) * (lf - la)).sum(-1)              # KL(full || additive) per cell
        contrib = cell_n / cell_n.sum() * kl
        near_s = {r["code"]: r for r in json.loads((d / "code_summary_near.json").read_text())}
        far_s = {r["code"]: r for r in json.loads((d / "code_summary_far.json").read_text())}
        cells = []
        for i in np.argsort(-contrib.ravel())[:6]:
            a, b = divmod(int(i), int(Kf))
            pf, pa = np.exp(lf[a, b]), np.exp(la[a, b])
            j = int(np.argmax(np.abs(pf - pa)))
            cells.append({
                "near": a, "far": b, "share": float(cell_n[a, b] / cell_n.sum()), "kl": float(kl[a, b]),
                "near_entity": near_s[a]["nearest_entity_top3"] if a in near_s else "",
                "far_hp": far_s[b]["health_mean"] if b in far_s else None,
                "far_energy": far_s[b]["energy_mean"] if b in far_s else None,
                "far_sleeping": far_s[b]["sleeping"] if b in far_s else None,
                "event": SEGMENT_CLASS_NAMES[j], "p_full": float(pf[j]), "p_additive": float(pa[j]),
            })
        res["interaction_gain"] = res["additive"] - res["full"]
        res["near_gain"] = res["marginal"] - res["near"]
        res["far_gain_given_near"] = res["near"] - res["additive"]
        res["top_cells"] = cells
        report[d.name] = res
        print(d.name, json.dumps({k: round(v, 4) for k, v in res.items() if k != "top_cells"}), flush=True)
        for cell in cells:
            print("   ", json.dumps(cell), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "interaction.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    sys.exit(main())
