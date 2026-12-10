"""Pretrained dual VQ (``dual_ind_Kf8``): loading, codes, and online training.

``frozen``: codes from the checkpoint trained on flat-PPO data, never updated.
``joint``: the same checkpoint keeps training on the HRL agent's own rollouts
with its original losses (next-event segment target + discounted future
events).  No RL gradient reaches the VQ, so the codes keep their meaning.

Online labels follow ``craftax.abstraction_probe.labels`` / ``data``:
* segment target: next event row within ``cap`` steps (death if the episode
  ends by death first, none if ``cap`` steps pass), censored rows masked;
* discounted target F_g(t) = sum_u g^(u-t) [events_u, death_u], standardised
  with the train-split statistics of the offline data.  The rollout tail is
  bootstrapped with the far head's own prediction (stop-gradient).
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax import serialization

from craftax.abstraction_probe import dual
from craftax.abstraction_probe.config import NUM_ACHIEVEMENTS
from craftax.abstraction_probe.model import EPS, VQState, segment_probs, update_vq

LIGHT_COL = 1343
NUM_SEG = NUM_ACHIEVEMENTS + 2
DEATH, NONE = NUM_ACHIEVEMENTS, NUM_ACHIEVEMENTS + 1


class VQRunState(NamedTuple):
    params: dict
    opt_state: object
    near: VQState
    far: VQState
    step: jax.Array


def dual_config(**kw):
    return replace(dual.DualConfig(k_near=8, k_far=8, mode="independent"), **kw)


def load(path, cfg, obs_dim=1345):
    params, (vn, vf) = dual.init(jax.random.PRNGKey(0), cfg, obs_dim)
    template = {"params": params, "vq_near": vn._asdict(), "vq_far": vf._asdict()}
    restored = serialization.from_bytes(template, Path(path).read_bytes())
    return (jax.tree.map(jnp.asarray, restored["params"]),
            VQState(**{k: jnp.asarray(v) for k, v in restored["vq_near"].items()}),
            VQState(**{k: jnp.asarray(v) for k, v in restored["vq_far"].items()}))


def load_disc_stats(path, std_floor=0.1):
    """Offline train-split stats.  eat_plant / collect_diamond are almost absent
    in the flat-PPO data (std ~0.015), so one event would standardise to ~66 and
    dominate the loss; their std is floored at ``std_floor``."""
    d = json.loads(Path(path).read_text())
    std = jnp.maximum(jnp.asarray(d["std"], jnp.float32), std_floor)
    return jnp.asarray(d["mean"], jnp.float32), std


def to_batch(obs, achievements, g_prev):
    return {"obs_u8": jnp.rint(obs * 10.0).astype(jnp.uint8),
            "obs_light": obs[..., LIGHT_COL],
            "achievements": achievements, "g_prev": g_prev}


def codes(cfg, vq: VQRunState, obs):
    batch = {"obs_u8": jnp.rint(obs * 10.0).astype(jnp.uint8), "obs_light": obs[..., LIGHT_COL]}
    zn, zf = dual.encode(vq.params, cfg, batch)
    cn, _, _ = dual.quantise(zn, vq.near)
    cf, _, _ = dual.quantise(zf, vq.far)
    return cn, cf


def far_prediction(cfg, vq: VQRunState, obs, achievements, g_prev, mean, std):
    """De-standardised far-head prediction (bootstrap of the discounted target)."""
    out = dual.forward(vq.params, (vq.near, vq.far), cfg, to_batch(obs, achievements, g_prev), True)
    return jax.lax.stop_gradient(out["far"]) * std + mean


def online_labels(events, done, death, boot_F, gammas, cap, mean, std):
    """Reverse scan over [T, N] rollout rows.

    events [T,N,22] bool (repeats included), done/death [T,N] bool,
    boot_F [N, 23*G] de-standardised far prediction at s_T.
    """
    T, N = done.shape
    G = len(gammas)
    gam = jnp.repeat(jnp.asarray(gammas, jnp.float32), NUM_ACHIEVEMENTS + 1)
    e23 = jnp.concatenate([events, death[..., None]], -1).astype(jnp.float32)
    e = jnp.tile(e23, (1, 1, G))

    def step(carry, x):
        y, dist, resolved, F = carry
        ev, d, de, e_t = x
        cnt = ev.sum(-1, keepdims=True).astype(jnp.float32)
        has = cnt[:, 0] > 0
        y_ev = jnp.concatenate([ev / jnp.maximum(cnt, 1.0), jnp.zeros((N, 2))], -1)
        y_death = jax.nn.one_hot(jnp.full((N,), DEATH), NUM_SEG)
        dead = d & de & ~has
        timeout = d & ~de & ~has
        y = jnp.where(has[:, None], y_ev, jnp.where(dead[:, None], y_death,
                                                    jnp.where(timeout[:, None], 0.0, y)))
        dist = jnp.where(has | d, 1, dist + 1)
        resolved = jnp.where(has | dead, True, jnp.where(timeout, False, resolved))
        F = e_t + gam * jnp.where(d[:, None], 0.0, F)
        return (y, dist, resolved, F), (y, dist, resolved, F)

    init = (jnp.zeros((N, NUM_SEG)), jnp.zeros((N,), jnp.int32),
            jnp.zeros((N,), bool), boot_F)
    _, (y, dist, resolved, F) = jax.lax.scan(
        step, init, (events.astype(jnp.float32), done, death, e), reverse=True)
    within = resolved & (dist <= cap)
    none = ~within & (dist >= cap)
    seg_y = jnp.where(within[..., None], y, 0.0)
    seg_y = jnp.where(none[..., None], jax.nn.one_hot(NONE, NUM_SEG), seg_y)
    return {"seg_y": seg_y, "seg_valid": within | none, "seg_tau": dist,
            "seg_tau_valid": within, "disc": (F - mean) / std}


def vq_loss(params, vqs, cfg, batch):
    out = dual.forward(params, vqs, cfg, batch, True)
    p = segment_probs(out["logits_near"], jnp.ones((out["tau"].shape[0], NUM_ACHIEVEMENTS)))
    w = batch["seg_valid"].astype(jnp.float32)
    ce = -jnp.sum(w * jnp.sum(batch["seg_y"] * jnp.log(p + EPS), -1)) / (w.sum() + EPS)
    tv = batch["seg_tau_valid"].astype(jnp.float32)
    err = (out["tau"][:, 0] - jnp.log(jnp.maximum(batch["seg_tau"], 1).astype(jnp.float32))) ** 2
    tau_loss = jnp.sum(err * tv) / (tv.sum() + EPS)
    far = jnp.mean((out["far"] - batch["disc"]) ** 2)
    total = ce + cfg.tau_weight * tau_loss + cfg.far_weight * far + cfg.commitment * out["commit"]
    return total, ({"vq/ce": ce, "vq/tau": tau_loss, "vq/far_mse": far, "vq/commit": out["commit"]}, out)


def make_optimizer(lr):
    return optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr))


def train_steps(key, vq: VQRunState, cfg, optimizer, rows, num_steps, batch_size):
    """``num_steps`` minibatch updates on flattened rollout rows (dict of [M, ...])."""
    M = rows["seg_valid"].shape[0]
    kcfg_n = dual.vq_cfg(cfg, cfg.k_near)
    kcfg_f = dual.vq_cfg(cfg, cfg.k_far)

    def body(carry, k):
        vq = carry
        bk, k1, k2 = jax.random.split(k, 3)
        idx = jax.random.randint(bk, (batch_size,), 0, M)
        batch = jax.tree.map(lambda x: x[idx], rows)
        (_, (terms, out)), grads = jax.value_and_grad(vq_loss, has_aux=True)(
            vq.params, (vq.near, vq.far), cfg, batch)
        updates, opt_state = optimizer.update(grads, vq.opt_state, vq.params)
        params = optax.apply_updates(vq.params, updates)
        near, dn = update_vq(vq.near, kcfg_n, out["zn_near"], out["code_near"], vq.step, k1)
        far, df = update_vq(vq.far, kcfg_f, out["zn_far"], out["code_far"], vq.step, k2)
        terms = dict(terms, **{"vq/dead_near": dn.astype(jnp.float32),
                               "vq/dead_far": df.astype(jnp.float32)})
        return VQRunState(params, opt_state, near, far, vq.step + 1), terms

    vq, terms = jax.lax.scan(body, vq, jax.random.split(key, num_steps))
    return vq, jax.tree.map(jnp.mean, terms)


__all__ = ["VQRunState", "codes", "dual_config", "far_prediction", "load", "load_disc_stats",
           "online_labels", "train_steps", "make_optimizer"]
