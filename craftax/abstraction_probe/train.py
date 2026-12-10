"""Train and evaluate one VQ context model configuration."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from sklearn.metrics import roc_auc_score

from craftax.abstraction_probe import analysis as A
from craftax.abstraction_probe.config import DEATH_CLASS, NUM_ACHIEVEMENTS
from craftax.abstraction_probe.data import load_dataset
from craftax.abstraction_probe.model import (
    EPS, ModelConfig, Encoder, decode_obs, forward, init_model, initialise_codebook, l2n,
    loss_fn, segment_probs, update_vq, window_probs,
)


@dataclass(frozen=True)
class TrainConfig:
    data_dir: str = "/data/craftax/abstraction_probe/ppo_rnn_flat_s0_5M"
    output_root: str = "runs/abstraction_probe/vq"
    cap: int = 50
    window: int = 300
    seed: int = 0
    steps: int = 200_000
    warmup: int = 20_000
    batch_size: int = 1024
    lr: float = 3e-4
    eval_every: int = 1000
    val_rows: int = 65_536
    early_stop_patience: int = 10   # evaluations
    early_stop_min_steps: int = 1_000  # after warmup
    wandb: bool = True
    wandb_project: str = "craftax-sea-dynamic-planner"
    wandb_entity: str = "zaezae01"
    wandb_group: str = "abstraction_probe_ppo"


VARIANTS = {
    "base": {},
    "no_mask": {"use_mask": False},
    "vq_with_c": {"encoder_with_c": True},
    "no_tau": {"use_tau": False},
    "window_H300": {"target": "window"},
    "kmeans": {"assignment": "fixed"},
    "gprev_mask": {"mask_mode": "gprev"},
    # discounted future event counts (successor-feature target), no mask
    "disc_g0p9": {"target": "discounted", "gammas": (0.9,), "use_mask": False, "use_tau": False},
    "disc_g0p98": {"target": "discounted", "gammas": (0.98,), "use_mask": False, "use_tau": False},
    "disc_g0p995": {"target": "discounted", "gammas": (0.995,), "use_mask": False, "use_tau": False},
    "disc_multi": {"target": "discounted", "gammas": (0.9, 0.98, 0.995), "use_mask": False, "use_tau": False},
}


def run_name(variant, mcfg: ModelConfig, seed):
    prefix = "" if variant == "base" else f"{variant}_"
    return f"{prefix}K{mcfg.num_codes}_d{mcfg.code_dim}_s{seed}"


def kmeans_codes(data, k, seed):
    from sklearn.cluster import MiniBatchKMeans
    train = data["split"] == 0
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=8192, n_init=3)
    km.fit(data["hidden"][train].astype(np.float32))
    return km.predict(data["hidden"].astype(np.float32)).astype(np.int32)


DEVICE_FIELDS = ("obs_u8", "obs_light", "achievements", "g_prev", "seg_y", "seg_tau", "seg_tau_valid",
                 "win_y", "win_tau", "win_death")


def to_device(data, fixed_code):
    d = {k: jnp.asarray(data[k]) for k in DEVICE_FIELDS + ("disc",) if k in data}
    d["fixed_code"] = jnp.asarray(fixed_code)
    return d


def make_fns(mcfg: ModelConfig, tcfg: TrainConfig, ddata, pool, optimizer):
    # Device data is passed as jit arguments, never closed over (closures
    # would embed gigabytes of constants into the compiled program).
    def gather(dd, idx):
        return {k: v[idx] for k, v in dd.items()}

    def encode(params, batch):
        x = decode_obs(batch)
        if mcfg.encoder_with_c:
            x = jnp.concatenate([x, batch["achievements"].astype(jnp.float32)], -1)
        return l2n(Encoder(mcfg.code_dim, mcfg.hidden).apply({"params": params["encoder"]}, x))

    def step(carry, dd_pool):
        dd, pool_ = dd_pool
        params, opt_state, vq, step_i, key = carry
        key, bk, gk, vk, ik = jax.random.split(key, 5)
        idx = pool_[jax.random.randint(bk, (tcfg.batch_size,), 0, pool_.shape[0])]
        batch = gather(dd, idx)
        active = step_i >= tcfg.warmup
        if mcfg.assignment == "vq":
            vq = jax.lax.cond(
                (step_i == tcfg.warmup) & ~vq.initialised,
                lambda v: initialise_codebook(v, encode(params, batch), step_i, ik),
                lambda v: v, vq)
        (loss, (terms, aux)), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            params, vq, mcfg, batch, gk, active)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        dead = jnp.array(0)
        if mcfg.assignment == "vq":
            new_vq, dead = update_vq(vq, mcfg, aux["zn"], aux["code"], step_i, vk)
            vq = jax.tree.map(lambda n, o: jnp.where(active, n, o), new_vq, vq)
            dead = jnp.where(active, dead, 0)
        out = dict(terms, dead_resets=dead)
        return (params, opt_state, vq, step_i + 1, key), out

    @jax.jit
    def _train_chunk(carry, dd, pool_):
        def body(c, _):
            return step(c, (dd, pool_))
        carry, out = jax.lax.scan(body, carry, None, length=tcfg.eval_every)
        return carry, jax.tree.map(lambda x: x.mean() if x.dtype != jnp.int32 else x.sum(), out)

    def train_chunk(carry):
        return _train_chunk(carry, ddata, pool)

    @jax.jit
    def _predict(params, vq, dd, idx, active):
        batch = gather(dd, idx)
        logits, tau, aux = forward(params, vq, mcfg, batch, jax.random.PRNGKey(0), False, active)
        if mcfg.target == "discounted":
            return {"pred": logits, "code": aux["code"]}
        if mcfg.target == "segment":
            p = segment_probs(logits, aux["mask"])
            return {"p": p, "tau": tau, "code": aux["code"]}
        p_ev, p_death = window_probs(logits, aux["mask"])
        return {"p": p_ev, "p_death": p_death, "tau": tau, "code": aux["code"]}

    def predict_all(params, vq, rows, active):
        outs = []
        n = len(rows)
        padded = np.concatenate([rows, np.full((-n) % 16384, rows[0])])  # fixed shape
        for s in range(0, len(padded), 16384):
            outs.append(jax.device_get(_predict(params, vq, ddata, jnp.asarray(padded[s:s + 16384]), active)))
        return {k: np.concatenate([o[k] for o in outs])[:n] for k in outs[0]}
        return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}

    return train_chunk, predict_all


def ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(out)


def safe_auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def prediction_metrics(mcfg, data, rows, pred):
    m = {}
    if mcfg.target == "discounted":
        y = data["disc"][rows].astype(np.float32)
        p = pred["pred"]
        m["mse"] = float(np.mean((p - y) ** 2))
        r2 = 1 - ((p - y) ** 2).sum(0) / (((y - y.mean(0)) ** 2).sum(0) + 1e-8)
        m["r2_mean"] = float(r2.mean())
        D = NUM_ACHIEVEMENTS + 1
        for i, g in enumerate(mcfg.gammas):
            block = r2[i * D:(i + 1) * D]
            m[f"r2_mean_g{g}"] = float(block.mean())
            m[f"r2_death_g{g}"] = float(block[-1])
        m["loss"] = m["mse"]
        return m
    if mcfg.target == "segment":
        valid = data["seg_y_valid"][rows]
        y = data["seg_y"][rows][valid].astype(np.float32)
        p = pred["p"][valid]
        m["ce"] = float(-np.mean(np.sum(y * np.log(p + EPS), -1)))
        top = p.argmax(-1)
        correct = y[np.arange(len(y)), top] > 0
        m["top1_acc"] = float(correct.mean())
        m["ece"] = ece(p.max(-1), correct.astype(np.float32))
        tv = data["seg_tau_valid"][rows]
        m["tau_mae_log"] = float(np.abs(pred["tau"][tv, 0] - np.log(data["seg_tau"][rows][tv].clip(1))).mean())
        m["death_auroc"] = safe_auc(y[:, DEATH_CLASS] > 0.5, p[:, DEATH_CLASS])
        m["loss"] = m["ce"] + mcfg.tau_weight * float(
            np.mean((pred["tau"][tv, 0] - np.log(data["seg_tau"][rows][tv].clip(1))) ** 2))
    else:
        valid = data["win_valid"][rows]
        y = data["win_y"][rows][valid].astype(np.float32)
        p = pred["p"][valid]
        d = data["win_death"][rows][valid].astype(np.float32)
        pd = pred["p_death"][valid]
        p, pd = np.clip(p, EPS, 1 - 1e-7), np.clip(pd, EPS, 1 - 1e-7)
        bce = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(-1)
        dbce = -(d * np.log(pd) + (1 - d) * np.log(1 - pd))
        m["bce"] = float((bce + dbce).mean())
        m["death_auroc"] = safe_auc(d > 0.5, pd)
        aucs = [safe_auc(y[:, j] > 0.5, p[:, j]) for j in range(NUM_ACHIEVEMENTS)]
        m["event_auroc_macro"] = float(np.nanmean(aucs))
        pos = y > 0.5
        tau_t = np.log(data["win_tau"][rows][valid].astype(np.float32).clip(1))
        m["tau_mae_log"] = float(np.abs(pred["tau"][valid][pos] - tau_t[pos]).mean())
        m["loss"] = m["bce"] + mcfg.tau_weight * float(np.mean((pred["tau"][valid][pos] - tau_t[pos]) ** 2))
    return m


def mask_matrix(params, mcfg):
    if not mcfg.use_mask:
        return None
    return np.asarray(jax.nn.sigmoid(params["theta"]))


def main():
    p = argparse.ArgumentParser()
    from craftax.abstraction_probe.dual import DUAL_VARIANTS
    p.add_argument("--variant", default="base", choices=list(VARIANTS) + list(DUAL_VARIANTS))
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--code-dim", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=TrainConfig.steps)
    p.add_argument("--warmup", type=int, default=TrainConfig.warmup)
    p.add_argument("--cap", type=int, default=TrainConfig.cap)
    p.add_argument("--data-dir", default=TrainConfig.data_dir)
    p.add_argument("--output-root", default=TrainConfig.output_root)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--tag", default="", help="suffix appended to the variant name")
    a = p.parse_args()
    if a.variant in DUAL_VARIANTS:
        from craftax.abstraction_probe.dual import run
        return run(a, TrainConfig)

    mcfg = replace(ModelConfig(num_codes=a.K, code_dim=a.code_dim), **VARIANTS[a.variant])
    tcfg = TrainConfig(data_dir=a.data_dir, output_root=a.output_root, seed=a.seed,
                       steps=a.steps, warmup=a.warmup, cap=a.cap, wandb=not a.no_wandb)
    name = run_name(a.variant + a.tag, mcfg, a.seed)
    out_dir = Path(tcfg.output_root) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{name}] loading data", flush=True)
    t0 = time.time()
    data = load_dataset(tcfg.data_dir, tcfg.cap, tcfg.window,
                        with_hidden=mcfg.assignment == "fixed")
    fixed_code = (kmeans_codes(data, mcfg.num_codes, a.seed)
                  if mcfg.assignment == "fixed" else np.zeros(len(data["obs_u8"]), np.int32))
    if mcfg.target == "discounted":
        from craftax.abstraction_probe.data import add_discounted
        add_discounted(data, mcfg.gammas)
    valid_key = {"segment": "seg_y_valid", "window": "win_valid",
                 "discounted": "disc_valid"}[mcfg.target]
    train_rows = np.flatnonzero((data["split"] == 0) & data[valid_key])
    val_rows_all = np.flatnonzero((data["split"] == 1) & data[valid_key])
    rng = np.random.default_rng(0)
    val_rows = np.sort(rng.choice(val_rows_all, min(tcfg.val_rows, len(val_rows_all)), replace=False))
    test_rows = np.flatnonzero(data["split"] == 2)
    print(f"[{name}] rows train={len(train_rows)} val={len(val_rows_all)} "
          f"test={len(test_rows)} load={time.time() - t0:.0f}s", flush=True)

    ddata = to_device(data, fixed_code)
    pool = jnp.asarray(train_rows)
    key = jax.random.PRNGKey(a.seed)
    key, ik = jax.random.split(key)
    params, vq = init_model(ik, mcfg, data["obs_u8"].shape[1])
    optimizer = optax.adam(tcfg.lr)
    opt_state = optimizer.init(params)
    train_chunk, predict_all = make_fns(mcfg, tcfg, ddata, pool, optimizer)

    config = {"variant": a.variant + a.tag, "run_name": name, **{f"model/{k}": v for k, v in asdict(mcfg).items()},
              **{f"train/{k}": v for k, v in asdict(tcfg).items()},
              "data/train_rows": len(train_rows), "data/val_rows": len(val_rows_all),
              "data/test_rows": len(test_rows)}
    run = None
    if tcfg.wandb:
        import wandb
        run = wandb.init(project=tcfg.wandb_project, entity=tcfg.wandb_entity,
                         group=tcfg.wandb_group, name=name, config=config,
                         dir=str(out_dir))
        print(f"[{name}] wandb {run.url}", flush=True)

    carry = (params, opt_state, vq, jnp.array(0, jnp.int32), key)
    best = (np.inf, None, None, 0)
    bad = 0
    step = 0
    while step < tcfg.steps:
        carry, tr = train_chunk(carry)
        step += tcfg.eval_every
        params, _, vq = carry[0], carry[1], carry[2]
        active = step > tcfg.warmup
        pred = predict_all(params, vq, val_rows, jnp.array(active))
        vm = prediction_metrics(mcfg, data, val_rows, pred)
        cb, _ = A.codebook_stats(pred["code"], mcfg.num_codes)
        log = {f"train/{k}": float(v) for k, v in jax.device_get(tr).items()}
        log.update({f"val/{k}": v for k, v in vm.items()})
        log.update({f"val/{k}": v for k, v in cb.items()})
        mm = mask_matrix(params, mcfg)
        if mm is not None:
            hard = np.asarray(params["theta"]) > 0
            outdeg = hard.reshape(hard.shape[0], -1, NUM_ACHIEVEMENTS).any(1).sum(-1)
            used = np.bincount(pred["code"], minlength=mcfg.num_codes) > 0
            log["mask/outdeg_mean_used"] = float(outdeg[used].mean()) if used.any() else 0.0
            log["mask/density"] = float(hard.mean())
        if run:
            run.log(log, step=step)
        if step % 10_000 == 0:
            print(f"[{name}] step={step} train={log['train/total']:.4f} "
                  f"val_loss={vm['loss']:.4f} ppl={cb['codebook/perplexity']:.2f} "
                  f"active={cb['codebook/active_codes']}", flush=True)
        if step >= tcfg.warmup + tcfg.early_stop_min_steps:
            if vm["loss"] < best[0] - 1e-4:
                best = (vm["loss"], jax.device_get(params), jax.device_get(vq), step)
                bad = 0
            else:
                bad += 1
                if bad >= tcfg.early_stop_patience:
                    print(f"[{name}] early stop at {step} (best {best[3]})", flush=True)
                    break
    if best[1] is None:
        best = (np.nan, jax.device_get(carry[0]), jax.device_get(carry[2]), step)
    params, vq, best_step = best[1], best[2], best[3]

    # ---------- test evaluation ----------
    pred = predict_all(params, vq, test_rows, jnp.array(True))
    metrics = {"best_step": best_step, "stopped_step": step}
    metrics.update({f"test/{k}": v for k, v in prediction_metrics(mcfg, data, test_rows, pred).items()})
    codes = pred["code"].astype(np.int64)
    cb, freq = A.codebook_stats(codes, mcfg.num_codes)
    metrics.update(cb)
    variables = A.build_variables(data, test_rows)
    metrics.update(A.global_mi(codes, variables))
    metrics.update(A.within_group(codes, variables, variables["progress/c_id"], "within_c"))
    metrics.update(A.within_group(codes, variables, variables["progress/g_prev_id"], "within_gprev"))
    mm = mask_matrix(params, mcfg)
    outdeg = None
    if mm is not None:
        hard = np.asarray(params["theta"]) > 0
        outdeg = hard.reshape(hard.shape[0], -1, NUM_ACHIEVEMENTS).any(1).sum(-1)
        metrics["mask/outdeg_mean_used"] = float(outdeg[freq > 0].mean())
    seg = (data["seg_y"][test_rows], data["seg_y_valid"][test_rows])
    table = A.code_summary(codes, data, test_rows, variables, seg, mcfg.num_codes, outdeg)

    np.save(out_dir / "test_codes.npy", codes.astype(np.int16))
    np.save(out_dir / "code_freq.npy", freq)
    if mm is not None:
        np.save(out_dir / "mask_sigmoid.npy", mm)
    (out_dir / "params.msgpack").write_bytes(serialization.to_bytes({"params": params, "vq": vq._asdict()}))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "code_summary.json").write_text(json.dumps(table, indent=2))
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"[{name}] test " + json.dumps({k: metrics[k] for k in metrics if k.startswith("test/") or k.startswith("codebook/")}), flush=True)

    if run:
        import wandb
        run.summary.update(metrics)
        if table:
            cols = list(table[0].keys())
            run.log({"code_summary": wandb.Table(columns=cols, data=[[r.get(c) for c in cols] for r in table])})
        if mm is not None:
            fig = A.mask_heatmap(mm, f"{name} sigmoid(theta)")
            run.log({"mask_heatmap": wandb.Image(fig)})
        run.finish()
    print(f"[{name}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
