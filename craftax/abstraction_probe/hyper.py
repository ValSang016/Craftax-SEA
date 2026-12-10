"""Context = hyperedge over achievements, learned through a mask-only path.

    s_t -> trunk (MLP 256-256) -> z -> VQ (K codes) -> e_k
    e_k -> mask decoder (MLP) -> theta (22) -> hard Gumbel-sigmoid -> H[k] in {0,1}^22
    (c_t, g_prev) -> head (MLP) -> 24 event logits        (head never sees z / e_k)
    p = softmax(logits - floor * (1 - H[k]))               (death / none always on)

    loss = CE(next event) + sparsity * |H[k]| + commitment

The code can change the prediction only through H[k], so H[k] is the set of
achievements that context k needs: row k of the incidence matrix of a
hypergraph whose nodes are achievements and whose hyperedges are contexts.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization

from craftax.abstraction_probe import analysis as A
from craftax.abstraction_probe.config import (
    ACHIEVEMENT_NAMES, DEATH_CLASS, NUM_ACHIEVEMENTS, SEGMENT_CLASS_NAMES,
)
from craftax.abstraction_probe.data import load_dataset
from craftax.abstraction_probe.model import (
    EPS, Encoder, Head, ModelConfig, VQState, decode_obs, gumbel_sigmoid_hard,
    initialise_codebook, l2n, update_vq,
)


@dataclass(frozen=True)
class HyperConfig:
    num_codes: int = 8
    code_dim: int = 16
    hidden: int = 256
    sparsity: float = 0.03       # penalty per achievement kept in a hyperedge
    floor: float = 5.0           # logit penalty for achievements outside it
    theta_init: float = 3.0      # masks start fully on
    gumbel_temperature: float = 1.0
    commitment: float = 0.25
    ema_decay: float = 0.99
    dead_code_steps: int = 500


class MaskDecoder(nn.Module):
    hidden: int
    theta_init: float

    @nn.compact
    def __call__(self, e):
        x = nn.relu(nn.Dense(self.hidden)(e))
        return nn.Dense(NUM_ACHIEVEMENTS, bias_init=nn.initializers.constant(self.theta_init))(x)


def vq_cfg(cfg):
    return ModelConfig(num_codes=cfg.num_codes, code_dim=cfg.code_dim,
                       ema_decay=cfg.ema_decay, dead_code_steps=cfg.dead_code_steps)


def init(key, cfg: HyperConfig, obs_dim):
    k1, k2, k3, k4 = jax.random.split(key, 4)
    d = cfg.code_dim
    c0, g0 = jnp.zeros((1, NUM_ACHIEVEMENTS)), jnp.zeros((1, NUM_ACHIEVEMENTS + 1))
    params = {
        "trunk": Encoder(d, cfg.hidden).init(k1, jnp.zeros((1, obs_dim)))["params"],
        "mask": MaskDecoder(cfg.hidden, cfg.theta_init).init(k2, jnp.zeros((1, d)))["params"],
        "head": Head(NUM_ACHIEVEMENTS + 2, 1, cfg.hidden).init(k3, jnp.zeros((1, 0)), c0, g0)["params"],
    }
    vq = VQState(l2n(jax.random.normal(k4, (cfg.num_codes, d))), jnp.ones((cfg.num_codes,)),
                 jnp.zeros((cfg.num_codes, d)), jnp.zeros((cfg.num_codes,), jnp.int32), jnp.array(False))
    return params, vq


def encode(params, cfg, batch):
    return l2n(Encoder(cfg.code_dim, cfg.hidden).apply({"params": params["trunk"]}, decode_obs(batch)))


def theta_of(params, cfg, e):
    return MaskDecoder(cfg.hidden, cfg.theta_init).apply({"params": params["mask"]}, e)


def forward(params, vq, cfg: HyperConfig, batch, key, train, active):
    zn = encode(params, cfg, batch)
    book = l2n(vq.codebook)
    code = jnp.argmin(((zn[:, None, :] - book[None]) ** 2).sum(-1), -1)
    e = book[code]
    zq = zn + jax.lax.stop_gradient(e - zn)
    commit = jnp.mean(jnp.sum((zn - jax.lax.stop_gradient(e)) ** 2, -1))
    # During warm-up the mask is decoded from the continuous z, so the trunk
    # already learns context features before the codebook is switched on.
    theta = theta_of(params, cfg, jnp.where(active, zq, zn))
    if train:
        m = gumbel_sigmoid_hard(key, theta, cfg.gumbel_temperature)
    else:
        m = (theta > 0).astype(jnp.float32)
    c = batch["achievements"].astype(jnp.float32)
    g = batch["g_prev"].astype(jnp.float32)
    logits, _ = Head(NUM_ACHIEVEMENTS + 2, 1, cfg.hidden).apply(
        {"params": params["head"]}, jnp.zeros((c.shape[0], 0)), c, g)
    m_ext = jnp.concatenate([m, jnp.ones((m.shape[0], 2))], -1)
    logp = jax.nn.log_softmax(logits - cfg.floor * (1.0 - m_ext), -1)
    return {"logp": logp, "mask": m, "theta": theta, "code": code, "zn": zn, "commit": commit}


def loss_fn(params, vq, cfg, batch, key, active):
    out = forward(params, vq, cfg, batch, key, True, active)
    y = batch["seg_y"].astype(jnp.float32)
    ce = -jnp.mean(jnp.sum(y * out["logp"], -1))
    size = jnp.mean(jnp.sum(out["mask"], -1))          # straight-through gradient
    total = ce + cfg.sparsity * size + jnp.where(active, cfg.commitment * out["commit"], 0.0)
    return total, ({"total": total, "ce": ce, "mask_size": size, "commit": out["commit"]}, out)


def make_fns(cfg, tcfg, ddata, pool, optimizer):
    def step(carry, dd, pool_):
        params, opt_state, vq, i, key = carry
        key, bk, ik, mk, vk = jax.random.split(key, 5)
        idx = pool_[jax.random.randint(bk, (tcfg.batch_size,), 0, pool_.shape[0])]
        batch = {k: v[idx] for k, v in dd.items()}
        active = i >= tcfg.warmup
        vq = jax.lax.cond((i == tcfg.warmup) & ~vq.initialised,
                          lambda v: initialise_codebook(v, encode(params, cfg, batch), i, ik),
                          lambda v: v, vq)
        (_, (terms, out)), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, vq, cfg, batch, mk, active)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        new_vq, dead = update_vq(vq, vq_cfg(cfg), out["zn"], out["code"], i, vk)
        vq = jax.tree.map(lambda a, b: jnp.where(active, a, b), new_vq, vq)
        return (params, opt_state, vq, i + 1, key), dict(terms, dead=jnp.where(active, dead, 0))

    @jax.jit
    def _chunk(carry, dd, pool_):
        carry, out = jax.lax.scan(lambda c, _: step(c, dd, pool_), carry, None, length=tcfg.eval_every)
        return carry, jax.tree.map(lambda x: x.mean() if x.dtype != jnp.int32 else x.sum(), out)

    @jax.jit
    def _predict(params, vq, dd, idx, active):
        batch = {k: v[idx] for k, v in dd.items()}
        out = forward(params, vq, cfg, batch, jax.random.PRNGKey(0), False, active)
        return {"p": jnp.exp(out["logp"]), "code": out["code"], "mask": out["mask"]}

    def predict_all(params, vq, rows, active):
        n, bs = len(rows), 16384
        padded = np.concatenate([rows, np.full((-n) % bs, rows[0])])
        outs = [jax.device_get(_predict(params, vq, ddata, jnp.asarray(padded[s:s + bs]), active))
                for s in range(0, len(padded), bs)]
        return {k: np.concatenate([o[k] for o in outs])[:n] for k in outs[0]}

    return (lambda carry: _chunk(carry, ddata, pool)), predict_all


def pred_metrics(cfg, data, rows, pred):
    from craftax.abstraction_probe.train import ece, safe_auc
    y = data["seg_y"][rows].astype(np.float32)
    valid = data["seg_y_valid"][rows]
    y, p, m = y[valid], pred["p"][valid], pred["mask"][valid]
    out = {"ce": float(-np.mean(np.sum(y * np.log(p + EPS), -1)))}
    top = p.argmax(-1)
    correct = y[np.arange(len(y)), top] > 0
    out["top1_acc"] = float(correct.mean())
    out["ece"] = ece(p.max(-1), correct.astype(np.float32))
    out["death_auroc"] = safe_auc(y[:, DEATH_CLASS] > 0.5, p[:, DEATH_CLASS])
    out["mask_size"] = float(m.sum(-1).mean())
    ya = y[:, :NUM_ACHIEVEMENTS]
    # share of the true achievement mass that falls inside the row's hyperedge
    out["mask_coverage"] = float((ya * m).sum() / (ya.sum() + EPS))
    out["loss"] = out["ce"] + cfg.sparsity * out["mask_size"]
    return out


def hyperedges(params, vq, cfg):
    """Incidence matrix H [K, 22] (hard) and its sigmoid scores."""
    theta = np.asarray(theta_of(params, cfg, l2n(jnp.asarray(vq.codebook))))
    return (theta > 0).astype(np.int8), 1.0 / (1.0 + np.exp(-theta))


def empirical_next(codes, y, valid, K):
    """P(next event | code) on rows with a valid segment label, [K, 24]."""
    out = np.zeros((K, y.shape[1]))
    for k in range(K):
        m = (codes == k) & valid
        if m.any():
            s = y[m].astype(np.float64).sum(0)
            out[k] = s / s.sum()
    return out


def run(a):
    from craftax.abstraction_probe.train import TrainConfig
    cfg = HyperConfig(num_codes=a.K, code_dim=a.code_dim, sparsity=a.sparsity, floor=a.floor)
    tcfg = TrainConfig(data_dir=a.data_dir, output_root=a.output_root, seed=a.seed,
                       steps=a.steps, warmup=a.warmup, cap=a.cap, wandb=not a.no_wandb)
    name = f"hyper{a.tag}_K{cfg.num_codes}_d{cfg.code_dim}_s{a.seed}"
    out_dir = Path(tcfg.output_root) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[{name}] loading data", flush=True)
    data = load_dataset(tcfg.data_dir, tcfg.cap, tcfg.window)
    train_rows = np.flatnonzero((data["split"] == 0) & data["seg_y_valid"])
    val_all = np.flatnonzero((data["split"] == 1) & data["seg_y_valid"])
    val_rows = np.sort(np.random.default_rng(0).choice(val_all, min(tcfg.val_rows, len(val_all)), replace=False))
    test_rows = np.flatnonzero(data["split"] == 2)
    print(f"[{name}] rows train={len(train_rows)} val={len(val_all)} test={len(test_rows)} "
          f"load={time.time() - t0:.0f}s", flush=True)

    fields = ("obs_u8", "obs_light", "achievements", "g_prev", "seg_y")
    ddata = {k: jnp.asarray(data[k]) for k in fields}
    key = jax.random.PRNGKey(a.seed)
    key, ik = jax.random.split(key)
    params, vq = init(ik, cfg, data["obs_u8"].shape[1])
    optimizer = optax.adam(tcfg.lr)
    chunk, predict_all = make_fns(cfg, tcfg, ddata, jnp.asarray(train_rows), optimizer)

    config = {"variant": "hyper" + a.tag, "run_name": name,
              **{f"model/{k}": v for k, v in asdict(cfg).items()},
              **{f"train/{k}": v for k, v in asdict(tcfg).items()}}
    run_ = None
    if tcfg.wandb:
        import wandb
        run_ = wandb.init(project=tcfg.wandb_project, entity=tcfg.wandb_entity,
                          group=tcfg.wandb_group, name=name, config=config, dir=str(out_dir))
        print(f"[{name}] wandb {run_.url}", flush=True)

    carry = (params, optimizer.init(params), vq, jnp.array(0, jnp.int32), key)
    best, bad, step = (np.inf, None, None, 0), 0, 0
    while step < tcfg.steps:
        carry, tr = chunk(carry)
        step += tcfg.eval_every
        params, vq = carry[0], carry[2]
        pred = predict_all(params, vq, val_rows, jnp.array(step > tcfg.warmup))
        vm = pred_metrics(cfg, data, val_rows, pred)
        log = {f"train/{k}": float(v) for k, v in jax.device_get(tr).items()}
        log.update({f"val/{k}": v for k, v in vm.items()})
        cb, _ = A.codebook_stats(pred["code"], cfg.num_codes)
        log.update({f"val/{k}": v for k, v in cb.items()})
        if run_:
            run_.log(log, step=step)
        if step % 5_000 == 0:
            print(f"[{name}] step={step} val_loss={vm['loss']:.4f} ce={vm['ce']:.4f} "
                  f"mask_size={vm['mask_size']:.2f} cover={vm['mask_coverage']:.3f} "
                  f"ppl={log['val/codebook/perplexity']:.2f}", flush=True)
        if step >= tcfg.warmup + tcfg.early_stop_min_steps:
            if vm["loss"] < best[0] - 1e-4:
                best, bad = (vm["loss"], jax.device_get(params), jax.device_get(vq), step), 0
            else:
                bad += 1
                if bad >= tcfg.early_stop_patience:
                    print(f"[{name}] early stop at {step} (best {best[3]})", flush=True)
                    break
    if best[1] is None:
        best = (np.nan, jax.device_get(carry[0]), jax.device_get(carry[2]), step)
    params, vq, best_step = best[1], best[2], best[3]

    pred = predict_all(params, vq, test_rows, jnp.array(True))
    metrics = {"best_step": best_step, "stopped_step": step}
    metrics.update({f"test/{k}": v for k, v in pred_metrics(cfg, data, test_rows, pred).items()})
    codes = pred["code"].astype(np.int64)
    K = cfg.num_codes
    H, score = hyperedges(params, vq, cfg)
    cb, freq = A.codebook_stats(codes, K)
    metrics.update(cb)
    used = freq >= 0.001
    sizes = H.sum(1)
    metrics["hyper/size_mean_used"] = float(sizes[used].mean())
    metrics["hyper/size_min_used"] = int(sizes[used].min())
    metrics["hyper/size_max_used"] = int(sizes[used].max())
    metrics["hyper/distinct_used"] = int(len({tuple(r) for r in H[used]}))
    metrics["hyper/nodes_covered"] = int((H[used].sum(0) > 0).sum())
    inter = H[used].astype(float) @ H[used].T
    union = sizes[used][:, None] + sizes[used][None] - inter
    jac = inter / np.maximum(union, 1)
    iu = np.triu_indices(int(used.sum()), 1)
    metrics["hyper/jaccard_mean"] = float(jac[iu].mean()) if len(iu[0]) else float("nan")
    emp = empirical_next(codes, data["seg_y"][test_rows], data["seg_y_valid"][test_rows], K)
    ach = emp[:, :NUM_ACHIEVEMENTS]
    metrics["hyper/emp_mass_inside"] = float(((ach * H).sum(1) / (ach.sum(1) + EPS))[used] @ freq[used] / freq[used].sum())

    variables = A.build_variables(data, test_rows)
    metrics.update(A.global_mi(codes, variables))
    metrics.update(A.within_group(codes, variables, variables["progress/c_id"], "within_c"))
    table = A.code_summary(codes, data, test_rows, variables,
                           (data["seg_y"][test_rows], data["seg_y_valid"][test_rows]), K, mask_outdeg=sizes)
    for row in table:
        row["hyperedge"] = ", ".join(n for n, h in zip(ACHIEVEMENT_NAMES, H[row["code"]]) if h)
    (out_dir / "code_summary.json").write_text(json.dumps(table, indent=2))
    np.save(out_dir / "test_codes.npy", codes.astype(np.int16))
    np.save(out_dir / "incidence.npy", H)
    np.save(out_dir / "incidence_score.npy", score)
    np.save(out_dir / "empirical_next.npy", emp)
    np.save(out_dir / "code_freq.npy", freq)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    (out_dir / "params.msgpack").write_bytes(serialization.to_bytes({"params": params, "vq": vq._asdict()}))
    print(f"[{name}] test " + json.dumps({k: v for k, v in metrics.items()
                                          if k.startswith(("test/", "hyper/", "codebook/"))}), flush=True)
    for row in table:
        print(f"[{name}] code {row['code']} freq={row['freq']:.3f} |H|={row['mask_outdeg']} "
              f"H={{{row['hyperedge']}}} next=[{row['next_event_top3']}] ent=[{row['nearest_entity_top3']}] "
              f"hp={row['health_mean']:.1f}", flush=True)
    if run_:
        import wandb
        cols = list(table[0].keys())
        run_.log({"code_summary": wandb.Table(columns=cols, data=[[r.get(c) for c in cols] for r in table]),
                  "incidence": wandb.Image(A.mask_heatmap(score, f"{name} hyperedge score"))})
        run_.summary.update(metrics)
        run_.finish()
    print(f"[{name}] done in {time.time() - t0:.0f}s", flush=True)


def main():
    from craftax.abstraction_probe.train import TrainConfig
    p = argparse.ArgumentParser()
    p.add_argument("--variant", default="hyper")
    p.add_argument("--K", type=int, default=8)
    p.add_argument("--code-dim", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sparsity", type=float, default=HyperConfig.sparsity)
    p.add_argument("--floor", type=float, default=HyperConfig.floor)
    p.add_argument("--steps", type=int, default=TrainConfig.steps)
    p.add_argument("--warmup", type=int, default=TrainConfig.warmup)
    p.add_argument("--cap", type=int, default=TrainConfig.cap)
    p.add_argument("--data-dir", default=TrainConfig.data_dir)
    p.add_argument("--output-root", default=TrainConfig.output_root)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--tag", default="")
    run(p.parse_args())


if __name__ == "__main__":
    main()
