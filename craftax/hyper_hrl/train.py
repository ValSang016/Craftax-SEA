"""Stage 3: train a goal selector on a frozen goal-conditioned PPO-RNN worker.

    python -m craftax.hyper_hrl.train --arm H4 --seed 0 --output runs/hyper_hrl/H4_s0

Loop per env step: the frozen worker acts toward the current goal; an option
ends on goal success, 300-step timeout or episode end; the selector then
picks the next goal from the candidates (hypergraph mask or the pairwise
oracle graph) given its arm's inputs.  The selector is trained with SMDP PPO
on the environment reward (first-time achievements + 0.1 * health change).

Arms (selector inputs; all also see c_t and the candidate mask):
  H0 random | H1 c_t | H2 +near | H3 +far | H4 +near+far |
  H4J +near+far with the VQ trained jointly | H5 +raw obs | H4P H4 with the pairwise graph
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState

from craftax.hyper_hrl import masks
from craftax.hyper_hrl import vq_online as V
from craftax.sea.checkpoint import load_params, save_params
from craftax.sea.env import make_sea_craftax_classic_env
from craftax.sea.goal import GoalState, load_oracle_graph
from craftax.sea.metrics import ACHIEVEMENT_NAMES, rollout_episode_metrics
from craftax.sea.networks import ActorCriticRNN, ScannedGRU
from craftax.sea.vector_env import SeaAutoResetVecEnv
from craftax.sea_planner.goals import (
    PlannerGoalRuntime,
    advance_goal_progress,
    get_goal_candidates,
    high_level_option_done,
)
from craftax.sea_planner.metrics import scores_from_counts

REPO = Path(__file__).resolve().parents[2]
NG = 22
ARMS = {
    # name: (near, far, obs, graph, learn, joint_vq)
    "H0": (False, False, False, "hyper", False, False),
    "H1": (False, False, False, "hyper", True, False),
    "H2": (True, False, False, "hyper", True, False),
    "H3": (False, True, False, "hyper", True, False),
    "H4": (True, True, False, "hyper", True, False),
    "H4J": (True, True, False, "hyper", True, True),
    "H5": (False, False, True, "hyper", True, False),
    "H4P": (True, True, False, "pair", True, False),
}
IDX = {n: ACHIEVEMENT_NAMES.index(n) for n in ("collect_drink", "eat_cow", "eat_plant", "wake_up")}


@dataclass(frozen=True)
class Config:
    arm: str = "H4"
    seed: int = 0
    total_timesteps: int = 50_000_000
    num_envs: int = 1024
    num_steps: int = 256
    worker: str = "artifacts/abstraction_probe/policies/K2-woLeaf-s0/goal_policy.msgpack"
    vq_dir: str = "artifacts/abstraction_probe/vq/dual_ind_Kf8_K8_d16_s{seed}"
    disc_stats: str = "artifacts/abstraction_probe/vq/disc_stats.json"
    oracle_graph: str = "craftax_classic_22.npz"
    goal_timeout: int = 300
    reselection: str = "half"  # as the worker was trained
    # Selector PPO (SMDP: one sample per option).
    lr: float = 3e-4
    gamma: float = 0.99  # per env step
    gae_lambda: float = 0.95  # per decision
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    epochs: int = 4
    minibatches: int = 4
    decision_capacity: int = 65536
    hidden: int = 256
    # Joint VQ.
    vq_lr: float = 1e-4
    vq_ema_decay: float = 0.999
    vq_steps: int = 32
    vq_batch: int = 1024
    vq_cap: int = 50
    # Env (the worker's training env).
    combat: str = "org"
    health_reward_coef: float = 0.1
    idle_timeout: int = 10_000
    log_interval: int = 5


class Selector(nn.Module):
    hidden: int

    @nn.compact
    def __call__(self, x, cand):
        def mlp(h, out, scale):
            h = nn.tanh(nn.Dense(self.hidden, kernel_init=nn.initializers.orthogonal(np.sqrt(2)))(h))
            h = nn.tanh(nn.Dense(self.hidden, kernel_init=nn.initializers.orthogonal(np.sqrt(2)))(h))
            return nn.Dense(out, kernel_init=nn.initializers.orthogonal(scale))(h)

        logits = mlp(x, NG, 0.01)
        logits = jnp.where(cand, logits, -1e9)
        value = mlp(x, 1, 1.0)[..., 0]
        return logits, value


class Step(NamedTuple):
    feat: jax.Array
    cand: jax.Array
    goal: jax.Array
    logp: jax.Array
    value: jax.Array
    decision: jax.Array
    reward: jax.Array
    done: jax.Array
    death: jax.Array
    achievements: jax.Array  # terminal achievements (episode metrics)
    episode_length: jax.Array
    option_end: jax.Array
    success: jax.Array
    timeout: jax.Array
    ended_goal: jax.Array
    vit: jax.Array  # vitals at the decision state
    code_near: jax.Array
    code_far: jax.Array
    # joint VQ rows
    obs: jax.Array
    ach_t: jax.Array
    g_prev: jax.Array
    events: jax.Array


def make_train(cfg: Config, env, runtime, worker_params, vq_cfg, vq0, disc_mean, disc_std,
               pair_graph, metrics_callback=None, checkpoint_callback=None):
    use_near, use_far, use_obs, graph_kind, learn, joint = ARMS[cfg.arm]
    vec = SeaAutoResetVecEnv(env, cfg.num_envs, 16)
    params = env.default_params
    N, T = cfg.num_envs, cfg.num_steps
    num_updates = cfg.total_timesteps // (N * T)
    worker = ActorCriticRNN(action_dim=env.action_space(params).n, hidden_size=256,
                            pixel=False, num_objectives=NG)
    selector = Selector(cfg.hidden)
    reselectable = runtime.reselectable
    vq_opt = V.make_optimizer(cfg.vq_lr)
    vq_cfg_ema = vq_cfg.__class__(**{**asdict(vq_cfg), "ema_decay": cfg.vq_ema_decay})

    def features(obs, completed, cand, vq):
        parts = [completed.astype(jnp.float32), cand.astype(jnp.float32)]
        cn, cf = V.codes(vq_cfg, vq, obs)
        if use_near:
            parts.append(jax.nn.one_hot(cn, vq_cfg.k_near))
        if use_far:
            parts.append(jax.nn.one_hot(cf, vq_cfg.k_far))
        if use_obs:
            parts.append(obs)
        return jnp.concatenate(parts, -1), cn, cf

    def candidates(obs, completed):
        remaining = ~completed | reselectable
        if graph_kind == "pair":
            return get_goal_candidates(completed, pair_graph, allow_unready_goals=False,
                                       allow_completed_goals=reselectable)
        return masks.with_fallback(masks.hypergraph_mask(obs), remaining)

    def decide(key, sel_params, obs, completed, vq):
        cand = candidates(obs, completed)
        feat, cn, cf = features(obs, completed, cand, vq)
        logits, value = selector.apply(sel_params, feat, cand)
        if not learn:
            logits = jnp.where(cand, 0.0, -1e9)
        goal = jax.random.categorical(key, logits)
        logp = jax.nn.log_softmax(logits)[jnp.arange(N), goal]
        return feat, cand, goal.astype(jnp.int32), logp, value, cn, cf

    def train(key):
        key, rk, ik, dk = jax.random.split(key, 4)
        obs, env_state = vec.reset(rk, params)
        feat0, _, _ = features(obs, jnp.zeros((N, NG), bool), jnp.ones((N, NG), bool), vq0)
        sel_params = selector.init(ik, feat0, jnp.ones((N, NG), bool))
        sel = TrainState.create(apply_fn=selector.apply, params=sel_params,
                                tx=optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm),
                                               optax.adam(cfg.lr, eps=1e-5)))
        completed = jnp.zeros((N, NG), bool)
        pend = decide(dk, sel.params, obs, completed, vq0)
        goal_state = GoalState(pend[2], completed, jnp.full((N,), NG))
        hidden = ScannedGRU.initialize_carry(N, 256)
        g_prev = jnp.zeros((N, NG + 1), bool).at[:, NG].set(True)
        runner = dict(sel=sel, vq=vq0, env_state=env_state, obs=obs, hidden=hidden,
                      reset=jnp.ones((N,), bool), goal_state=goal_state, pend=pend,
                      new_option=jnp.ones((N,), bool), duration=jnp.zeros((N,), jnp.int32),
                      g_prev=g_prev, key=key, env_steps=jnp.asarray(0, jnp.int32))

        def env_step(r, _):
            key, ak, sk, dk = jax.random.split(r["key"], 4)
            gs = r["goal_state"]
            feat, cand, goal, logp, value, cn, cf = r["pend"]
            obs = r["obs"]
            hidden, logits, _ = worker.apply(worker_params, r["hidden"], obs[None], r["reset"][None],
                                             gs.objective[None], gs.completed[None])
            action = jax.random.categorical(ak, logits[0])
            ach_t = r["env_state"].env_state.achievements
            next_obs, env_state, ev_count, done, info = vec.step(sk, r["env_state"], action, params)
            progress, _, goal_done, _, _, _ = advance_goal_progress(
                runtime, gs, done, info["event_count"], info["new_achievements"],
                info["achievement_events"])
            duration = r["duration"] + 1
            option_end = high_level_option_done(goal_done, duration, done, cfg.goal_timeout)
            reward = info["event_count"] + info["health_reward"]
            death = info["death_done"] & done
            events = info["achievement_events"]
            new_pend = decide(dk, r["sel"].params, next_obs, progress.completed, r["vq"])
            pend = jax.tree.map(lambda a, b: jnp.where(option_end.reshape((N,) + (1,) * (a.ndim - 1)), a, b),
                                new_pend, r["pend"])
            g_prev = jnp.where(events.any(-1, keepdims=True),
                               jnp.concatenate([events, jnp.zeros((N, 1), bool)], -1), r["g_prev"])
            g_prev = jnp.where(done[:, None], jnp.zeros_like(g_prev).at[:, NG].set(True), g_prev)
            row = Step(feat, cand, goal, logp, value, r["new_option"], reward, done, death,
                       info["achievements"], info["episode_length"], option_end,
                       goal_done & option_end, option_end & ~goal_done & ~done, gs.objective,
                       masks.vitals(obs), cn, cf,
                       obs if joint else jnp.zeros((N, 0)), ach_t, r["g_prev"], events)
            r = dict(r, key=key, env_state=env_state, obs=next_obs, hidden=hidden, reset=done | option_end,
                     goal_state=progress.replace(objective=jnp.where(option_end, new_pend[2], gs.objective)),
                     pend=pend, new_option=option_end, duration=jnp.where(option_end, 0, duration),
                     g_prev=g_prev, env_steps=r["env_steps"] + N)
            return r, row

        def smdp_gae(rows, boot_v):
            def step(carry, x):
                node_v, node_a, seg_r, seg_d = carry
                r, d, dec, v = x
                seg_r = jnp.where(d, r, r + cfg.gamma * seg_r)
                seg_d = jnp.where(d, 0.0, cfg.gamma * seg_d)
                delta = seg_r + seg_d * node_v - v
                a = delta + cfg.gae_lambda * seg_d * node_a
                node_v = jnp.where(dec, v, node_v)
                node_a = jnp.where(dec, a, node_a)
                seg_r = jnp.where(dec, 0.0, seg_r)
                seg_d = jnp.where(dec, 1.0, seg_d)
                return (node_v, node_a, seg_r, seg_d), a

            init = (boot_v, jnp.zeros_like(boot_v), jnp.zeros_like(boot_v), jnp.ones_like(boot_v))
            _, adv = jax.lax.scan(step, init, (rows.reward, rows.done, rows.decision, rows.value),
                                  reverse=True)
            return adv

        def ppo(sel, key, rows, adv):
            flat = lambda x: x.reshape((T * N,) + x.shape[2:])
            dec = flat(rows.decision)
            key, pk = jax.random.split(key)
            order = jnp.argsort(-(dec.astype(jnp.float32) + 0.5 * jax.random.uniform(pk, dec.shape)))
            idx = order[:cfg.decision_capacity]
            data = (flat(rows.feat)[idx], flat(rows.cand)[idx], flat(rows.goal)[idx],
                    flat(rows.logp)[idx], flat(rows.value)[idx], flat(adv)[idx], dec[idx].astype(jnp.float32))
            w = data[-1]
            a = data[5]
            mu = (a * w).sum() / jnp.maximum(w.sum(), 1)
            sd = jnp.sqrt(((a - mu) ** 2 * w).sum() / jnp.maximum(w.sum(), 1)) + 1e-8
            data = data[:5] + ((a - mu) / sd, w, a + data[4])

            def loss_fn(p, b):
                feat, cand, goal, old_logp, old_v, nadv, w, target = b
                logits, v = selector.apply(p, feat, cand)
                lp_all = jax.nn.log_softmax(logits)
                lp = jnp.take_along_axis(lp_all, goal[:, None], 1)[:, 0]
                ratio = jnp.exp(lp - old_logp)
                pg = -jnp.minimum(ratio * nadv, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * nadv)
                vc = old_v + jnp.clip(v - old_v, -cfg.clip, cfg.clip)
                vl = 0.5 * jnp.maximum((v - target) ** 2, (vc - target) ** 2)
                p_all = jnp.exp(lp_all)
                ent = -jnp.sum(jnp.where(cand, p_all * lp_all, 0.0), -1)
                ws = jnp.maximum(w.sum(), 1)
                pg, vl, ent = (pg * w).sum() / ws, (vl * w).sum() / ws, (ent * w).sum() / ws
                kl = ((old_logp - lp) * w).sum() / ws
                return pg + cfg.vf_coef * vl - cfg.ent_coef * ent, (pg, vl, ent, kl)

            M = cfg.decision_capacity // cfg.minibatches

            def epoch(carry, _):
                sel, key = carry
                key, k = jax.random.split(key)
                perm = jax.random.permutation(k, cfg.decision_capacity)
                batches = jax.tree.map(lambda x: x[perm].reshape((cfg.minibatches, M) + x.shape[1:]), data)

                def mb(sel, b):
                    (_, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(sel.params, b)
                    return sel.apply_gradients(grads=g), aux

                sel, aux = jax.lax.scan(mb, sel, batches)
                return (sel, key), aux

            (sel, key), aux = jax.lax.scan(epoch, (sel, key), None, length=cfg.epochs)
            names = ("sel/pg_loss", "sel/value_loss", "sel/entropy", "sel/approx_kl")
            return sel, {n: x.mean() for n, x in zip(names, aux)}, dec.sum() - w.sum()

        def update(r, _):
            r, rows = jax.lax.scan(env_step, r, None, length=T)
            key, bk, vk = jax.random.split(r["key"], 3)
            # Bootstrap: selector value at the final state (new decision or mid-option).
            cand_T = candidates(r["obs"], r["goal_state"].completed)
            feat_T, _, _ = features(r["obs"], r["goal_state"].completed, cand_T, r["vq"])
            _, boot_v = selector.apply(r["sel"].params, feat_T, cand_T)
            adv = smdp_gae(rows, boot_v)
            metrics = {}
            sel = r["sel"]
            if learn:
                sel, m, dropped = ppo(sel, bk, rows, adv)
                metrics.update(m)
                metrics["sel/dropped_decisions"] = jnp.asarray(dropped, jnp.float32)
            vq = r["vq"]
            if joint:
                boot_F = V.far_prediction(vq_cfg, vq, r["obs"], r["env_state"].env_state.achievements,
                                          r["g_prev"], disc_mean, disc_std)
                lab = V.online_labels(rows.events, rows.done, rows.death, boot_F, vq_cfg.gammas,
                                      cfg.vq_cap, disc_mean, disc_std)
                batch = V.to_batch(rows.obs, rows.ach_t, rows.g_prev)
                batch.update(lab)
                flat = jax.tree.map(lambda x: x.reshape((T * N,) + x.shape[2:]), batch)
                vq, m = V.train_steps(vk, vq, vq_cfg_ema, vq_opt, flat, cfg.vq_steps, cfg.vq_batch)
                metrics.update(m)
            r = dict(r, sel=sel, vq=vq, key=key)

            # ---- metrics (sums; ratios are formed by the logger) ----
            dec = rows.decision
            end = rows.option_end
            ep = rollout_episode_metrics(SimpleNamespace(
                env_done=rows.done, achievements=rows.achievements, episode_length=rows.episode_length))
            onehot_end = jax.nn.one_hot(rows.ended_goal, NG) * end[..., None]
            onehot_dec = jax.nn.one_hot(rows.goal, NG) * dec[..., None]
            vit = rows.vit
            low = {"drink": (vit[..., 2] <= 3), "food": (vit[..., 1] <= 3),
                   "energy": (vit[..., 3] <= 3), "health": (vit[..., 0] <= 3)}
            survival = (rows.goal == IDX["collect_drink"]) | (rows.goal == IDX["eat_cow"]) | (
                rows.goal == IDX["eat_plant"]) | (rows.goal == IDX["wake_up"])
            right = {"drink": rows.goal == IDX["collect_drink"],
                     "food": (rows.goal == IDX["eat_cow"]) | (rows.goal == IDX["eat_plant"]),
                     "energy": rows.goal == IDX["wake_up"], "health": survival}
            f32 = lambda x: x.astype(jnp.float32).sum()
            metrics.update({
                "episode_count": ep["episode_count"],
                "achievement_success_count": ep["achievement_success_count"],
                "episode_length_sum": ep["episode_length_sum"],
                "episode_return_sum": ep["episode_return_sum"],
                "death_count": f32(rows.death),
                "reward_sum": rows.reward.sum(),
                "option_count": f32(end),
                "goal_end_count": onehot_end.sum((0, 1)),
                "goal_success_count": (onehot_end * rows.success[..., None]).sum((0, 1)),
                "goal_timeout_count": (onehot_end * rows.timeout[..., None]).sum((0, 1)),
                "goal_chosen_count": onehot_dec.sum((0, 1)),
                "decision_count": f32(dec),
                "cand_size_sum": (rows.cand.sum(-1) * dec).sum().astype(jnp.float32),
                "code_near_count": (jax.nn.one_hot(rows.code_near, vq_cfg.k_near) * dec[..., None]).sum((0, 1)),
                "code_far_count": (jax.nn.one_hot(rows.code_far, vq_cfg.k_far) * dec[..., None]).sum((0, 1)),
                **{f"low_{k}_decisions": f32(dec & low[k]) for k in low},
                **{f"low_{k}_right": f32(dec & low[k] & right[k]) for k in low},
                "env_steps": r["env_steps"],
            })
            if metrics_callback is not None:
                jax.debug.callback(metrics_callback, metrics, ordered=True)
            if checkpoint_callback is not None:
                update_i = r["env_steps"] // (N * T)
                jax.lax.cond(update_i % (cfg.log_interval * 20) == 0,
                             lambda _: jax.debug.callback(checkpoint_callback, r["sel"].params,
                                                          r["vq"].params, r["vq"].near, r["vq"].far,
                                                          ordered=True),
                             lambda _: None, None)
            return r, None

        r, _ = jax.lax.scan(update, runner, None, length=num_updates)
        return r

    return train


class Logger:
    """Accumulates per-update sums and logs ratios every ``interval`` updates."""

    def __init__(self, cfg, out, use_wandb, wandb_kwargs):
        self.cfg, self.out, self.win, self.n = cfg, out, {}, 0
        self.t0, self.last_steps, self.history = time.time(), 0, []
        self.wandb = None
        if use_wandb:
            import wandb
            self.wandb = wandb
            self.run = wandb.init(config=asdict(cfg), dir=str(out), **wandb_kwargs)
            wandb.define_metric("env_steps")
            wandb.define_metric("*", step_metric="env_steps")

    def __call__(self, m):
        m = {k: np.asarray(v, np.float64) for k, v in m.items()}
        steps = int(m.pop("env_steps"))
        for k, v in m.items():
            self.win[k] = self.win.get(k, 0.0) + v
        self.n += 1
        if self.n % self.cfg.log_interval:
            return
        w, self.win, upd = self.win, {}, self.cfg.log_interval
        rec = {"env_steps": steps}
        eps = w["episode_count"]
        if eps > 0:
            s = scores_from_counts(w["achievement_success_count"], eps)
            rec["crafter_score22"] = s["crafter_score22"]
            rec["crafter_score21"] = s["crafter_score21"]
            for name, rate in s["achievement_success_rate"].items():
                rec[f"achievements/{name}"] = 100.0 * rate
            rec["episode_length"] = w["episode_length_sum"] / eps
            rec["episode_return"] = w["episode_return_sum"] / eps
            rec["death_rate"] = w["death_count"] / eps
        rec["episodes_in_window"] = eps
        opts = max(w["option_count"], 1.0)
        rec["option/mean_duration"] = upd * self.cfg.num_envs * self.cfg.num_steps / opts
        rec["option/success_rate"] = w["goal_success_count"].sum() / opts
        rec["option/timeout_rate"] = w["goal_timeout_count"].sum() / opts
        dec = max(w["decision_count"], 1.0)
        rec["option/candidates_mean"] = w["cand_size_sum"] / dec
        for i, name in enumerate(ACHIEVEMENT_NAMES):
            ends = w["goal_end_count"][i]
            rec[f"goal_chosen/{name}"] = w["goal_chosen_count"][i] / dec
            if ends > 0:
                rec[f"goal_success/{name}"] = 100.0 * w["goal_success_count"][i] / ends
        for k in ("drink", "food", "energy", "health"):
            d = w[f"low_{k}_decisions"]
            if d > 0:
                rec[f"survival/low_{k}_right_choice"] = w[f"low_{k}_right"] / d
            rec[f"survival/low_{k}_decision_frac"] = d / dec
        for which in ("near", "far"):
            c = w[f"code_{which}_count"]
            p = c / max(c.sum(), 1.0)
            rec[f"codes/{which}_perplexity"] = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
        for k, v in w.items():
            if k.startswith(("sel/", "vq/")):
                rec[k] = float(v) / upd
        now = time.time()
        rec["sps"] = (steps - self.last_steps) / max(now - self.t0, 1e-6)
        self.t0, self.last_steps = now, steps
        self.history.append(rec)
        with (self.out / "progress.jsonl").open("a") as f:
            f.write(json.dumps({k: float(v) for k, v in rec.items()}) + "\n")
        print(f"[{self.cfg.arm} s{self.cfg.seed}] steps={steps/1e6:.1f}M score22={rec.get('crafter_score22', 0):.2f} "
              f"len={rec.get('episode_length', 0):.0f} death={rec.get('death_rate', 0):.2f} "
              f"opt_succ={rec['option/success_rate']:.2f} ent={rec.get('sel/entropy', 0):.3f} "
              f"sps={rec['sps']:.0f}", flush=True)
        if self.wandb:
            self.wandb.log(rec)

    def finish(self):
        if self.history:
            (self.out / "final.json").write_text(json.dumps(self.history[-1], indent=2))
        if self.wandb:
            for k, v in (self.history[-1] if self.history else {}).items():
                self.run.summary[f"final/{k}"] = v
            self.wandb.finish()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", choices=tuple(ARMS), required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", required=True)
    p.add_argument("--total-timesteps", type=int, default=Config.total_timesteps)
    p.add_argument("--num-envs", type=int, default=Config.num_envs)
    p.add_argument("--num-steps", type=int, default=Config.num_steps)
    p.add_argument("--worker", default=Config.worker)
    p.add_argument("--log-interval", type=int, default=Config.log_interval)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--wandb-project", default="craftax-sea-dynamic-planner")
    p.add_argument("--wandb-entity", default="zaezae01")
    p.add_argument("--wandb-group", default="hyper_hrl")
    a = p.parse_args()
    cfg = Config(arm=a.arm, seed=a.seed, total_timesteps=a.total_timesteps, num_envs=a.num_envs,
                 num_steps=a.num_steps, worker=a.worker, log_interval=a.log_interval,
                 decision_capacity=min(Config.decision_capacity, a.num_envs * a.num_steps // 2))
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    env = make_sea_craftax_classic_env(symbolic=True, idle_timeout=cfg.idle_timeout, mortal=True,
                                       combat=cfg.combat, health_reward_coef=cfg.health_reward_coef)
    runtime = PlannerGoalRuntime(graph=jnp.zeros((NG, NG), jnp.int8), achievement_ids=tuple(range(NG)),
                                 allow_completed_goals=cfg.reselection)
    graph, ids = load_oracle_graph(REPO / cfg.oracle_graph)
    assert ids == tuple(range(NG)), ids
    worker = ActorCriticRNN(action_dim=env.action_space(env.default_params).n, hidden_size=256,
                            pixel=False, num_objectives=NG)
    template = worker.init(jax.random.PRNGKey(0), jnp.zeros((1, 256)), jnp.zeros((1, 1, 1345)),
                           jnp.zeros((1, 1), bool), jnp.zeros((1, 1), jnp.int32), jnp.zeros((1, 1, NG), bool))
    worker_params = load_params(REPO / cfg.worker, template)
    vq_cfg = V.dual_config()
    vq_path = REPO / cfg.vq_dir.format(seed=cfg.seed) / "params.msgpack"
    vp, vn, vf = V.load(vq_path, vq_cfg)
    opt = V.make_optimizer(cfg.vq_lr)
    vq0 = V.VQRunState(vp, opt.init(vp), vn, vf, jnp.asarray(0, jnp.int32))
    mean, std = V.load_disc_stats(REPO / cfg.disc_stats)

    logger = Logger(cfg, out, not a.no_wandb, dict(
        project=a.wandb_project, entity=a.wandb_entity, group=a.wandb_group,
        name=f"hrl_{cfg.arm}_s{cfg.seed}", job_type=f"hrl_{cfg.arm}", tags=["hyper_hrl", cfg.arm, f"seed{cfg.seed}"]))

    def checkpoint(sel_params, vq_params, near, far):
        save_params(out / "selector_latest.msgpack", sel_params)
        if ARMS[cfg.arm][5]:
            save_params(out / "vq_latest.msgpack", {"params": vq_params, "vq_near": near._asdict(),
                                                    "vq_far": far._asdict()})

    try:
        train = jax.jit(make_train(cfg, env, runtime, worker_params, vq_cfg, vq0, mean, std,
                                   jnp.asarray(graph), logger, checkpoint))
        r = train(jax.random.PRNGKey(1000 + cfg.seed))
        jax.block_until_ready(r["env_steps"])
        jax.effects_barrier()
        save_params(out / "selector.msgpack", r["sel"].params)
        if ARMS[cfg.arm][5]:
            save_params(out / "vq.msgpack", {"params": r["vq"].params, "vq_near": r["vq"].near._asdict(),
                                             "vq_far": r["vq"].far._asdict()})
    finally:
        logger.finish()


if __name__ == "__main__":
    main()
