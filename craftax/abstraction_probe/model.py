"""VQ context model with per-code event masks (JAX/Flax).

Flow: s_t -> encoder -> z -> L2-normalised nearest code k (EMA codebook,
straight-through) -> head(z_q, c_t, g_prev) -> next-event logits, masked by
the code's hard Gumbel-sigmoid mask M^(k).

VQ and Gumbel-mask logic follow FCDL (Hwang et al., ICML 2024,
``fcdl/model/nearest_embed.py`` and ``fcdl/model/gumbel.py``), rewritten.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Optional

import flax.linen as nn
import jax
import jax.numpy as jnp

from craftax.abstraction_probe.config import NUM_ACHIEVEMENTS

EPS = 1e-8


@dataclass(frozen=True)
class ModelConfig:
    num_codes: int = 16
    code_dim: int = 16
    hidden: int = 256
    target: str = "segment"        # segment | window | discounted
    gammas: tuple = ()             # discounted target horizons
    use_mask: bool = True
    mask_mode: str = "code"        # code (K x 22) | gprev (K x 23 x 22)
    use_tau: bool = True
    encoder_with_c: bool = False
    assignment: str = "vq"         # vq | fixed (k-means codes given as input)
    commitment: float = 0.25
    ema_decay: float = 0.99
    dead_code_steps: int = 500
    mask_sparsity: float = 1e-3
    tau_weight: float = 0.1
    gumbel_temperature: float = 1.0
    theta_init: float = 3.0


class Encoder(nn.Module):
    code_dim: int
    hidden: int = 256

    @nn.compact
    def __call__(self, x):
        x = nn.relu(nn.Dense(self.hidden)(x))
        x = nn.relu(nn.Dense(self.hidden)(x))
        return nn.Dense(self.code_dim)(x)


class Head(nn.Module):
    num_logits: int
    num_tau: int
    hidden: int = 256

    @nn.compact
    def __call__(self, z, c, g):
        x = jnp.concatenate([z, c, g], -1)
        x = nn.relu(nn.Dense(self.hidden)(x))
        x = nn.relu(nn.Dense(self.hidden)(x))
        return nn.Dense(self.num_logits)(x), nn.Dense(self.num_tau)(x)


class VQState(NamedTuple):
    codebook: jax.Array   # [K, D]
    ema_size: jax.Array   # [K]
    ema_sum: jax.Array    # [K, D]
    last_used: jax.Array  # [K] int32
    initialised: jax.Array  # [] bool


LIGHT_COL = 1343  # symbolic obs: 1323 map, 12 inv, 4 vitals, 4 dir, light, sleep


def decode_obs(batch):
    """uint8 obs (x10) + float light column -> float32 symbolic obs."""
    obs = batch["obs_u8"].astype(jnp.float32) / 10.0
    return obs.at[:, LIGHT_COL].set(batch["obs_light"].astype(jnp.float32))


def l2n(x):
    return x / (jnp.linalg.norm(x, axis=-1, keepdims=True) + EPS)


def head_dims(cfg: ModelConfig):
    if cfg.target == "discounted":
        return (NUM_ACHIEVEMENTS + 1) * len(cfg.gammas), 1
    if cfg.target == "segment":
        return NUM_ACHIEVEMENTS + 2, 1
    return NUM_ACHIEVEMENTS + 1, NUM_ACHIEVEMENTS  # 22 events + death; tau per event


def init_model(key, cfg: ModelConfig, obs_dim: int):
    k1, k2 = jax.random.split(key)
    num_logits, num_tau = head_dims(cfg)
    in_dim = obs_dim + (NUM_ACHIEVEMENTS if cfg.encoder_with_c else 0)
    params = {
        "head": Head(num_logits, num_tau, cfg.hidden).init(
            k2, jnp.zeros((1, cfg.code_dim)), jnp.zeros((1, NUM_ACHIEVEMENTS)),
            jnp.zeros((1, NUM_ACHIEVEMENTS + 1)))["params"],
    }
    if cfg.assignment == "vq":
        params["encoder"] = Encoder(cfg.code_dim, cfg.hidden).init(
            k1, jnp.zeros((1, in_dim)))["params"]
    else:
        params["code_embed"] = 0.1 * jax.random.normal(k1, (cfg.num_codes, cfg.code_dim))
    if cfg.use_mask:
        shape = (cfg.num_codes, NUM_ACHIEVEMENTS)
        if cfg.mask_mode == "gprev":
            shape = (cfg.num_codes, NUM_ACHIEVEMENTS + 1, NUM_ACHIEVEMENTS)
        params["theta"] = jnp.full(shape, cfg.theta_init)
    K, D = cfg.num_codes, cfg.code_dim
    vq = VQState(
        codebook=l2n(jax.random.normal(k1, (K, D))),
        ema_size=jnp.ones((K,)),
        ema_sum=jnp.zeros((K, D)),
        last_used=jnp.zeros((K,), jnp.int32),
        initialised=jnp.array(False),
    )
    return params, vq


def gumbel_sigmoid_hard(key, logits, temperature):
    """Hard Gumbel-sigmoid with straight-through gradients."""
    u = jax.random.uniform(key, logits.shape, minval=1e-6, maxval=1 - 1e-6)
    noisy = (logits + jnp.log(u) - jnp.log1p(-u)) / temperature
    soft = jax.nn.sigmoid(noisy)
    hard = (soft > 0.5).astype(soft.dtype)
    return hard + soft - jax.lax.stop_gradient(soft)


def code_mask(params, cfg, code, g_prev, key, train, active):
    """Per-row 22-dim mask; all ones before VQ/mask activation."""
    if not cfg.use_mask:
        return jnp.ones((code.shape[0], NUM_ACHIEVEMENTS))
    theta = params["theta"][code]
    if cfg.mask_mode == "gprev":
        # Multi-event g_prev: a target is allowed if any active row allows it.
        theta = jnp.where(g_prev[:, :, None], theta, -1e9).max(1)
    if train:
        m = gumbel_sigmoid_hard(key, theta, cfg.gumbel_temperature)
    else:
        m = (theta > 0).astype(jnp.float32)
    return jnp.where(active, m, jnp.ones_like(m))


def forward(params, vq: VQState, cfg: ModelConfig, batch, key, train: bool, active):
    """Returns (logits, tau_pred, aux).  ``active``: VQ + mask switched on."""
    c = batch["achievements"].astype(jnp.float32)
    obs = decode_obs(batch)
    g = batch["g_prev"].astype(jnp.float32)
    if cfg.assignment == "vq":
        x = obs
        if cfg.encoder_with_c:
            x = jnp.concatenate([x, c], -1)
        zn = l2n(Encoder(cfg.code_dim, cfg.hidden).apply({"params": params["encoder"]}, x))
        book = l2n(vq.codebook)
        code = jnp.argmax(zn @ book.T, -1)
        e = book[code]
        zq = zn + jax.lax.stop_gradient(e - zn)
        z = jnp.where(active, zq, zn)
        commit = jnp.mean(jnp.sum((zn - jax.lax.stop_gradient(e)) ** 2, -1))
    else:
        code = batch["fixed_code"]
        zn = params["code_embed"][code]
        z = zn
        commit = jnp.array(0.0)
    mask = code_mask(params, cfg, code, batch["g_prev"], key, train, active)
    logits, tau = Head(*head_dims(cfg), cfg.hidden).apply({"params": params["head"]}, z, c, g)
    return logits, tau, {"code": code, "zn": zn, "commit": commit, "mask": mask}


def segment_probs(logits, mask):
    m = jnp.concatenate([mask, jnp.ones(mask.shape[:-1] + (2,))], -1)
    w = m * jnp.exp(logits - jax.lax.stop_gradient(logits.max(-1, keepdims=True)))
    return w / (w.sum(-1, keepdims=True) + EPS)


def window_probs(logits, mask):
    p_ev = mask * jax.nn.sigmoid(logits[:, :NUM_ACHIEVEMENTS])
    p_death = jax.nn.sigmoid(logits[:, NUM_ACHIEVEMENTS])
    return p_ev, p_death


LOG_EPS = float(jnp.log(EPS))


def window_bce(logits, mask, y, death):
    """Numerically stable masked BCE: p_j = M_j * sigmoid(l_j).

    log p = M log sigma(l) + (1-M) log eps, log(1-p) = M log sigma(-l);
    exact for hard M in {0,1} and differentiable through the ST mask.
    """
    l = logits[:, :NUM_ACHIEVEMENTS]
    log_p = mask * jax.nn.log_sigmoid(l) + (1 - mask) * LOG_EPS
    log_1mp = mask * jax.nn.log_sigmoid(-l)
    ev = -(y * log_p + (1 - y) * log_1mp).mean(-1)
    ld = logits[:, NUM_ACHIEVEMENTS]
    d = death.astype(jnp.float32)
    dbce = -(d * jax.nn.log_sigmoid(ld) + (1 - d) * jax.nn.log_sigmoid(-ld))
    return ev + dbce


def loss_fn(params, vq, cfg: ModelConfig, batch, key, active):
    logits, tau, aux = forward(params, vq, cfg, batch, key, True, active)
    terms = {}
    if cfg.target == "segment":
        p = segment_probs(logits, aux["mask"])
        y = batch["seg_y"].astype(jnp.float32)
        terms["pred"] = -jnp.mean(jnp.sum(y * jnp.log(p + EPS), -1))
        tv = batch["seg_tau_valid"].astype(jnp.float32)
        err = (tau[:, 0] - jnp.log(batch["seg_tau"].astype(jnp.float32).clip(1))) ** 2
        terms["tau"] = jnp.sum(err * tv) / (tv.sum() + EPS)
    elif cfg.target == "discounted":
        y = batch["disc"].astype(jnp.float32)
        terms["pred"] = jnp.mean((logits - y) ** 2)
        terms["tau"] = jnp.array(0.0)
    else:
        y = batch["win_y"].astype(jnp.float32)
        terms["pred"] = jnp.mean(window_bce(logits, aux["mask"], y, batch["win_death"]))
        err = (tau - jnp.log(batch["win_tau"].astype(jnp.float32).clip(1))) ** 2
        terms["tau"] = jnp.sum(err * y) / (y.sum() + EPS)
    total = terms["pred"]
    if cfg.use_tau:
        total = total + cfg.tau_weight * terms["tau"]
    if cfg.use_mask:
        sig = jax.nn.sigmoid(params["theta"])
        terms["sparsity"] = sig.reshape(sig.shape[0], -1).mean(-1).sum()
        total = total + jnp.where(active, cfg.mask_sparsity * terms["sparsity"], 0.0)
    terms["commit"] = aux["commit"]
    total = total + jnp.where(active, cfg.commitment * aux["commit"], 0.0)
    terms["total"] = total
    return total, (terms, aux)


def update_vq(vq: VQState, cfg: ModelConfig, zn, code, step, key):
    """EMA codebook update + dead-code re-initialisation (no gradients)."""
    zn = jax.lax.stop_gradient(zn)
    K = cfg.num_codes
    onehot = jax.nn.one_hot(code, K)
    n = onehot.sum(0)
    s = onehot.T @ zn
    d = cfg.ema_decay
    ema_size = d * vq.ema_size + (1 - d) * n
    ema_sum = d * vq.ema_sum + (1 - d) * s
    total = ema_size.sum()
    size = (ema_size + 1e-5) / (total + K * 1e-5) * total
    codebook = ema_sum / size[:, None]
    last_used = jnp.where(n > 0, step, vq.last_used)
    dead = (step - last_used) > cfg.dead_code_steps
    pick = jax.random.randint(key, (K,), 0, zn.shape[0])
    codebook = jnp.where(dead[:, None], zn[pick], codebook)
    ema_sum = jnp.where(dead[:, None], zn[pick], ema_sum)
    ema_size = jnp.where(dead, 1.0, ema_size)
    last_used = jnp.where(dead, step, last_used)
    return VQState(codebook, ema_size, ema_sum, last_used, vq.initialised), dead.sum()


def initialise_codebook(vq: VQState, zn, step, key):
    """Seed the codebook with random batch encodings when VQ switches on."""
    K = vq.codebook.shape[0]
    pick = jax.random.choice(key, zn.shape[0], (K,), replace=zn.shape[0] < K)
    book = jax.lax.stop_gradient(zn[pick])
    return VQState(book, jnp.ones((K,)), book, jnp.full((K,), step, jnp.int32),
                   jnp.array(True))
