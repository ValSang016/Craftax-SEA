"""Two-codebook VQ context model split by prediction horizon.

    s_t -> trunk (MLP 256-256) -+- linear -> z_near -> VQ_near (K_near)
                                +- linear -> z_far  -> VQ_far  (K_far)

    head_far (z_far, c_t, g_prev)                -> discounted future events
                                                    (gammas 0.98, 0.995)
    head_near(z_near [, z_far], c_t, g_prev)     -> next event (segment target) + log tau

``residual``: head_near also sees z_far, so z_near only needs short-horizon
information that z_far does not already carry.  ``independent``: each head
sees only its own code.  No masks here: this stage only checks whether the
two codebooks separate (surroundings vs. internal state).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from sklearn.metrics import mutual_info_score, normalized_mutual_info_score

from craftax.abstraction_probe import analysis as A
from craftax.abstraction_probe.config import DEATH_CLASS, NUM_ACHIEVEMENTS
from craftax.abstraction_probe.data import add_discounted, load_dataset
from craftax.abstraction_probe.model import (
    EPS, Head, ModelConfig, decode_obs, initialise_codebook, l2n, segment_probs,
    update_vq, VQState,
)

DUAL_VARIANTS = {
    "dual_res_Kf4": {"mode": "residual", "k_far": 4},
    "dual_res_Kf8": {"mode": "residual", "k_far": 8},
    "dual_ind_Kf4": {"mode": "independent", "k_far": 4},
    "dual_ind_Kf8": {"mode": "independent", "k_far": 8},
    "dual_ind_Kf5": {"mode": "independent", "k_far": 5},
}


@dataclass(frozen=True)
class DualConfig:
    k_near: int = 8
    k_far: int = 4
    code_dim: int = 16
    hidden: int = 256
    mode: str = "residual"
    gammas: tuple = (0.98, 0.995)
    far_weight: float = 1.0
    tau_weight: float = 0.1
    commitment: float = 0.25
    ema_decay: float = 0.99
    dead_code_steps: int = 500


class Trunk(nn.Module):
    hidden: int
    code_dim: int

    @nn.compact
    def __call__(self, x):
        x = nn.relu(nn.Dense(self.hidden)(x))
        x = nn.relu(nn.Dense(self.hidden)(x))
        return nn.Dense(self.code_dim, name="near")(x), nn.Dense(self.code_dim, name="far")(x)


def vq_cfg(cfg: DualConfig, k):
    return ModelConfig(num_codes=k, code_dim=cfg.code_dim, ema_decay=cfg.ema_decay,
                       dead_code_steps=cfg.dead_code_steps)


def init(key, cfg: DualConfig, obs_dim):
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    d = cfg.code_dim
    near_in = 2 * d if cfg.mode == "residual" else d
    far_out = (NUM_ACHIEVEMENTS + 1) * len(cfg.gammas)
    c0, g0 = jnp.zeros((1, NUM_ACHIEVEMENTS)), jnp.zeros((1, NUM_ACHIEVEMENTS + 1))
    params = {
        "trunk": Trunk(cfg.hidden, d).init(k1, jnp.zeros((1, obs_dim)))["params"],
        "head_near": Head(NUM_ACHIEVEMENTS + 2, 1, cfg.hidden).init(k2, jnp.zeros((1, near_in)), c0, g0)["params"],
        "head_far": Head(far_out, 1, cfg.hidden).init(k3, jnp.zeros((1, d)), c0, g0)["params"],
    }

    def vq(k, K):
        return VQState(l2n(jax.random.normal(k, (K, d))), jnp.ones((K,)), jnp.zeros((K, d)),
                       jnp.zeros((K,), jnp.int32), jnp.array(False))

    return params, (vq(k4, cfg.k_near), vq(k5, cfg.k_far))


def encode(params, cfg, batch):
    zn, zf = Trunk(cfg.hidden, cfg.code_dim).apply({"params": params["trunk"]}, decode_obs(batch))
    return l2n(zn), l2n(zf)


def quantise(zn, vq):
    book = l2n(vq.codebook)
    code = jnp.argmax(zn @ book.T, -1)
    e = book[code]
    zq = zn + jax.lax.stop_gradient(e - zn)
    commit = jnp.mean(jnp.sum((zn - jax.lax.stop_gradient(e)) ** 2, -1))
    return code, zq, commit


def forward(params, vqs, cfg: DualConfig, batch, active):
    zn_near, zn_far = encode(params, cfg, batch)
    code_n, zq_n, commit_n = quantise(zn_near, vqs[0])
    code_f, zq_f, commit_f = quantise(zn_far, vqs[1])
    z_near = jnp.where(active, zq_n, zn_near)
    z_far = jnp.where(active, zq_f, zn_far)
    c = batch["achievements"].astype(jnp.float32)
    g = batch["g_prev"].astype(jnp.float32)
    near_in = jnp.concatenate([z_near, z_far], -1) if cfg.mode == "residual" else z_near
    far_out = (NUM_ACHIEVEMENTS + 1) * len(cfg.gammas)
    logits_n, tau = Head(NUM_ACHIEVEMENTS + 2, 1, cfg.hidden).apply({"params": params["head_near"]}, near_in, c, g)
    logits_f, _ = Head(far_out, 1, cfg.hidden).apply({"params": params["head_far"]}, z_far, c, g)
    return {"logits_near": logits_n, "tau": tau, "far": logits_f, "code_near": code_n,
            "code_far": code_f, "zn_near": zn_near, "zn_far": zn_far,
            "commit": commit_n + commit_f}


def loss_fn(params, vqs, cfg, batch, active):
    out = forward(params, vqs, cfg, batch, active)
    p = segment_probs(out["logits_near"], jnp.ones((out["tau"].shape[0], NUM_ACHIEVEMENTS)))
    y = batch["seg_y"].astype(jnp.float32)
    ce = -jnp.mean(jnp.sum(y * jnp.log(p + EPS), -1))
    tv = batch["seg_tau_valid"].astype(jnp.float32)
    err = (out["tau"][:, 0] - jnp.log(batch["seg_tau"].astype(jnp.float32).clip(1))) ** 2
    tau_loss = jnp.sum(err * tv) / (tv.sum() + EPS)
    far = jnp.mean((out["far"] - batch["disc"].astype(jnp.float32)) ** 2)
    total = ce + cfg.tau_weight * tau_loss + cfg.far_weight * far
    total = total + jnp.where(active, cfg.commitment * out["commit"], 0.0)
    return total, ({"total": total, "ce": ce, "tau": tau_loss, "far_mse": far,
                    "commit": out["commit"]}, out)


def make_fns(cfg, tcfg, ddata, pool, optimizer):
    def step(carry, dd, pool_):
        params, opt_state, vqs, i, key = carry
        key, bk, ik1, ik2, vk1, vk2 = jax.random.split(key, 6)
        idx = pool_[jax.random.randint(bk, (tcfg.batch_size,), 0, pool_.shape[0])]
        batch = {k: v[idx] for k, v in dd.items()}
        active = i >= tcfg.warmup

        def maybe_init(vqs):
            zn, zf = encode(params, cfg, batch)
            return (initialise_codebook(vqs[0], zn, i, ik1), initialise_codebook(vqs[1], zf, i, ik2))

        vqs = jax.lax.cond((i == tcfg.warmup) & ~vqs[0].initialised, maybe_init, lambda v: v, vqs)
        (_, (terms, out)), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, vqs, cfg, batch, active)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        new_n, dn = update_vq(vqs[0], vq_cfg(cfg, cfg.k_near), out["zn_near"], out["code_near"], i, vk1)
        new_f, df = update_vq(vqs[1], vq_cfg(cfg, cfg.k_far), out["zn_far"], out["code_far"], i, vk2)
        sel = lambda n, o: jax.tree.map(lambda a, b: jnp.where(active, a, b), n, o)
        vqs = (sel(new_n, vqs[0]), sel(new_f, vqs[1]))
        terms = dict(terms, dead_near=jnp.where(active, dn, 0), dead_far=jnp.where(active, df, 0))
        return (params, opt_state, vqs, i + 1, key), terms

    @jax.jit
    def _chunk(carry, dd, pool_):
        carry, out = jax.lax.scan(lambda c, _: step(c, dd, pool_), carry, None, length=tcfg.eval_every)
        return carry, jax.tree.map(lambda x: x.mean() if x.dtype != jnp.int32 else x.sum(), out)

    @jax.jit
    def _predict(params, vqs, dd, idx, active):
        batch = {k: v[idx] for k, v in dd.items()}
        out = forward(params, vqs, cfg, batch, active)
        p = segment_probs(out["logits_near"], jnp.ones((idx.shape[0], NUM_ACHIEVEMENTS)))
        return {"p": p, "tau": out["tau"], "far": out["far"],
                "code_near": out["code_near"], "code_far": out["code_far"]}

    def predict_all(params, vqs, rows, active):
        n, bs = len(rows), 16384
        padded = np.concatenate([rows, np.full((-n) % bs, rows[0])])
        outs = [jax.device_get(_predict(params, vqs, ddata, jnp.asarray(padded[s:s + bs]), active))
                for s in range(0, len(padded), bs)]
        return {k: np.concatenate([o[k] for o in outs])[:n] for k in outs[0]}

    return (lambda carry: _chunk(carry, ddata, pool)), predict_all


def pred_metrics(cfg, data, rows, pred):
    from craftax.abstraction_probe.train import ece, safe_auc
    m = {}
    y = data["seg_y"][rows].astype(np.float32)
    valid = data["seg_y_valid"][rows]
    y, p = y[valid], pred["p"][valid]
    m["near/ce"] = float(-np.mean(np.sum(y * np.log(p + EPS), -1)))
    top = p.argmax(-1)
    correct = y[np.arange(len(y)), top] > 0
    m["near/top1_acc"] = float(correct.mean())
    m["near/ece"] = ece(p.max(-1), correct.astype(np.float32))
    m["near/death_auroc"] = safe_auc(y[:, DEATH_CLASS] > 0.5, p[:, DEATH_CLASS])
    tv = data["seg_tau_valid"][rows]
    tau_t = np.log(data["seg_tau"][rows][tv].clip(1))
    m["near/tau_mae_log"] = float(np.abs(pred["tau"][tv, 0] - tau_t).mean())
    yf = data["disc"][rows].astype(np.float32)
    pf = pred["far"]
    m["far/mse"] = float(np.mean((pf - yf) ** 2))
    r2 = 1 - ((pf - yf) ** 2).sum(0) / (((yf - yf.mean(0)) ** 2).sum(0) + 1e-8)
    D = NUM_ACHIEVEMENTS + 1
    for i, g in enumerate(cfg.gammas):
        m[f"far/r2_mean_g{g}"] = float(r2[i * D:(i + 1) * D].mean())
        m[f"far/r2_death_g{g}"] = float(r2[(i + 1) * D - 1])
    m["loss"] = (m["near/ce"] + cfg.tau_weight * float(np.mean((pred["tau"][tv, 0] - tau_t) ** 2))
                 + cfg.far_weight * m["far/mse"])
    return m


def run(a, tcfg_cls):
    spec = DUAL_VARIANTS[a.variant]
    cfg = replace(DualConfig(k_near=a.K, code_dim=a.code_dim), **spec)
    tcfg = tcfg_cls(data_dir=a.data_dir, output_root=a.output_root, seed=a.seed,
                    steps=a.steps, warmup=a.warmup, cap=a.cap, wandb=not a.no_wandb)
    name = f"{a.variant}{a.tag}_K{cfg.k_near}_d{cfg.code_dim}_s{a.seed}"
    out_dir = Path(tcfg.output_root) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[{name}] loading data", flush=True)
    data = load_dataset(tcfg.data_dir, tcfg.cap, tcfg.window)
    add_discounted(data, cfg.gammas)
    train_rows = np.flatnonzero((data["split"] == 0) & data["seg_y_valid"])
    val_all = np.flatnonzero((data["split"] == 1) & data["seg_y_valid"])
    val_rows = np.sort(np.random.default_rng(0).choice(val_all, min(tcfg.val_rows, len(val_all)), replace=False))
    test_rows = np.flatnonzero(data["split"] == 2)
    print(f"[{name}] rows train={len(train_rows)} val={len(val_all)} test={len(test_rows)} "
          f"load={time.time() - t0:.0f}s", flush=True)

    fields = ("obs_u8", "obs_light", "achievements", "g_prev", "seg_y", "seg_tau", "seg_tau_valid", "disc")
    ddata = {k: jnp.asarray(data[k]) for k in fields}
    key = jax.random.PRNGKey(a.seed)
    key, ik = jax.random.split(key)
    params, vqs = init(ik, cfg, data["obs_u8"].shape[1])
    optimizer = optax.adam(tcfg.lr)
    opt_state = optimizer.init(params)
    chunk, predict_all = make_fns(cfg, tcfg, ddata, jnp.asarray(train_rows), optimizer)

    config = {"variant": a.variant + a.tag, "run_name": name,
              **{f"model/{k}": v for k, v in asdict(cfg).items()},
              **{f"train/{k}": v for k, v in asdict(tcfg).items()}}
    run_ = None
    if tcfg.wandb:
        import wandb
        run_ = wandb.init(project=tcfg.wandb_project, entity=tcfg.wandb_entity,
                          group=tcfg.wandb_group, name=name, config=config, dir=str(out_dir))
        print(f"[{name}] wandb {run_.url}", flush=True)

    carry = (params, opt_state, vqs, jnp.array(0, jnp.int32), key)
    best, bad, step = (np.inf, None, None, 0), 0, 0
    while step < tcfg.steps:
        carry, tr = chunk(carry)
        step += tcfg.eval_every
        params, vqs = carry[0], carry[2]
        pred = predict_all(params, vqs, val_rows, jnp.array(step > tcfg.warmup))
        vm = pred_metrics(cfg, data, val_rows, pred)
        log = {f"train/{k}": float(v) for k, v in jax.device_get(tr).items()}
        log.update({f"val/{k}": v for k, v in vm.items()})
        for which, K in (("near", cfg.k_near), ("far", cfg.k_far)):
            cb, _ = A.codebook_stats(pred[f"code_{which}"], K)
            log.update({f"val/{which}/{k}": v for k, v in cb.items()})
        if run_:
            run_.log(log, step=step)
        if step % 10_000 == 0:
            print(f"[{name}] step={step} val_loss={vm['loss']:.4f} ce={vm['near/ce']:.4f} "
                  f"far_mse={vm['far/mse']:.4f} ppl_near={log['val/near/codebook/perplexity']:.2f} "
                  f"ppl_far={log['val/far/codebook/perplexity']:.2f}", flush=True)
        if step >= tcfg.warmup + tcfg.early_stop_min_steps:
            if vm["loss"] < best[0] - 1e-4:
                best, bad = (vm["loss"], jax.device_get(params), jax.device_get(vqs), step), 0
            else:
                bad += 1
                if bad >= tcfg.early_stop_patience:
                    print(f"[{name}] early stop at {step} (best {best[3]})", flush=True)
                    break
    if best[1] is None:
        best = (np.nan, jax.device_get(carry[0]), jax.device_get(carry[2]), step)
    params, vqs, best_step = best[1], best[2], best[3]

    pred = predict_all(params, vqs, test_rows, jnp.array(True))
    metrics = {"best_step": best_step, "stopped_step": step}
    metrics.update({f"test/{k}": v for k, v in pred_metrics(cfg, data, test_rows, pred).items()})
    cn = pred["code_near"].astype(np.int64)
    cf = pred["code_far"].astype(np.int64)
    joint = cn * cfg.k_far + cf
    variables = A.build_variables(data, test_rows)
    seg = (data["seg_y"][test_rows], data["seg_y_valid"][test_rows])
    for which, codes, K in (("near", cn, cfg.k_near), ("far", cf, cfg.k_far),
                            ("joint", joint, cfg.k_near * cfg.k_far)):
        cb, freq = A.codebook_stats(codes, K)
        metrics.update({f"{which}/{k}": v for k, v in cb.items()})
        metrics.update({f"{which}/{k}": v for k, v in A.global_mi(codes, variables).items()})
        metrics.update({f"{which}/{k}": v for k, v in A.within_group(codes, variables, variables["progress/c_id"], "within_c").items()})
        metrics.update({f"{which}/{k}": v for k, v in A.within_group(codes, variables, variables["progress/g_prev_id"], "within_gprev").items()})
        table = A.code_summary(codes, data, test_rows, variables, seg, K)
        (out_dir / f"code_summary_{which}.json").write_text(json.dumps(table, indent=2))
        np.save(out_dir / f"test_codes_{which}.npy", codes.astype(np.int16))
        if run_:
            import wandb
            if table:
                cols = list(table[0].keys())
                run_.log({f"code_summary_{which}": wandb.Table(columns=cols, data=[[r.get(c) for c in cols] for r in table])})
    metrics["cross/mi_near_far"] = float(mutual_info_score(cn, cf))
    metrics["cross/nmi_near_far"] = float(normalized_mutual_info_score(cn, cf))
    combo = np.zeros((cfg.k_near, cfg.k_far), np.int64)
    np.add.at(combo, (cn, cf), 1)
    np.save(out_dir / "combo_counts.npy", combo)
    metrics["joint/combos_used_0.1pct"] = int((combo / combo.sum() >= 0.001).sum())
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    (out_dir / "params.msgpack").write_bytes(serialization.to_bytes(
        {"params": params, "vq_near": vqs[0]._asdict(), "vq_far": vqs[1]._asdict()}))
    print(f"[{name}] test " + json.dumps({k: v for k, v in metrics.items() if k.startswith("test/")}), flush=True)
    if run_:
        run_.summary.update(metrics)
        run_.finish()
    print(f"[{name}] done in {time.time() - t0:.0f}s", flush=True)
