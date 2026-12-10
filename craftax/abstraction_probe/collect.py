"""Collect trajectories from a frozen flat PPO-RNN for the abstraction probe.

The policy acts with primitive actions only and samples stochastically from
its categorical distribution.  No HRL / option / goal machinery is used.

Every recorded row ``t`` describes the state ``s_t`` the policy saw and the
transition ``s_t -> s_{t+1}`` it produced:

* model inputs / targets: ``obs`` (s_t), ``achievements`` (c_t, unlocked
  before acting), ``events`` (achievement events of this transition,
  repeats included), ``done``, ``death``, ``episode_id``, ``step``;
* analysis only: vitals, inventory, distances, light level, sleeping;
* baseline only: ``hidden`` (GRU state after reading s_t) and ``action``.

Only complete episodes are written.  Once ``target_states`` rows are
committed, environments that finish stop recording, and collection ends
when every recording episode is complete.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, fields
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from craftax.abstraction_probe.config import (
    DISTANCE_ABSENT,
    DISTANCE_BLOCKS,
    DISTANCE_CLIP,
    CollectConfig,
)
from craftax.sea.env import make_sea_craftax_classic_env
from craftax.sea.networks import ActorCriticRNN, ScannedGRU
from craftax.sea.vector_env import SeaAutoResetVecEnv

END_DEATH, END_TIME, END_IDLE = 0, 1, 2


def entity_distances(state):
    """Minimum Manhattan distance from the player to each mob / block type.

    Uses the full 64x64 map, not only the 7x9 view.  Values are clipped to
    ``DISTANCE_CLIP``; ``DISTANCE_ABSENT`` means the entity does not exist.
    """

    pos = state.player_position
    rows = jnp.arange(state.map.shape[0])[:, None]
    cols = jnp.arange(state.map.shape[1])[None, :]
    grid = jnp.abs(rows - pos[0]) + jnp.abs(cols - pos[1])
    big = jnp.int32(10_000)

    def mob_distance(mobs):
        d = jnp.abs(mobs.position - pos).sum(-1)
        return jnp.min(jnp.where(mobs.mask, d, big))

    def block_distance(block):
        return jnp.min(jnp.where(state.map == block.value, grid, big))

    values = jnp.stack(
        [
            mob_distance(state.zombies),
            mob_distance(state.cows),
            mob_distance(state.skeletons),
            mob_distance(state.arrows),
        ]
        + [block_distance(b) for b in DISTANCE_BLOCKS]
    )
    clipped = jnp.minimum(values, DISTANCE_CLIP)
    return jnp.where(values >= big, DISTANCE_ABSENT, clipped).astype(jnp.uint8)


def state_features(state):
    """Per-env features of the (pre-action) Craftax state."""

    inv = state.inventory
    return {
        "achievements": state.achievements,
        "vitals": jnp.stack(
            [state.player_health, state.player_food,
             state.player_drink, state.player_energy], -1
        ).astype(jnp.uint8),
        "inventory": jnp.stack(
            [inv.wood, inv.stone, inv.coal, inv.iron, inv.diamond, inv.sapling,
             inv.wood_pickaxe, inv.stone_pickaxe, inv.iron_pickaxe,
             inv.wood_sword, inv.stone_sword, inv.iron_sword], -1
        ).astype(jnp.uint8),
        "distances": jax.vmap(entity_distances)(state),
        "light_level": state.light_level.astype(jnp.float16),
        "is_sleeping": state.is_sleeping,
        "step": state.timestep.astype(jnp.int32),
    }


def build_rollout(config: CollectConfig):
    env = make_sea_craftax_classic_env(
        symbolic=True,
        idle_timeout=config.idle_timeout,
        mortal=config.mortal,
        combat=config.combat,
        health_reward_coef=config.health_reward_coef,
    )
    params = env.default_params
    # reset_ratio=1: every finished env gets its own fresh world.
    vec_env = SeaAutoResetVecEnv(env, config.num_envs, reset_ratio=1)
    network = ActorCriticRNN(
        action_dim=env.action_space(params).n, hidden_size=config.hidden_size
    )
    zeros_obj = jnp.zeros((1, config.num_envs), dtype=jnp.int32)
    zeros_completed = jnp.zeros((1, config.num_envs, 1), dtype=bool)

    def step(carry, _):
        net_params, env_state, obs, last_done, hidden, key = carry
        key, action_key, step_key = jax.random.split(key, 3)
        hidden, logits, _ = network.apply(
            net_params, hidden, obs[None], last_done[None], zeros_obj, zeros_completed
        )
        action = jax.random.categorical(action_key, logits[0])  # stochastic
        feats = state_features(env_state.env_state)
        next_obs, next_state, _, done, info = vec_env.step(
            step_key, env_state, action, params
        )
        end_reason = jnp.where(
            info["death_done"], END_DEATH,
            jnp.where(info["time_done"], END_TIME, END_IDLE),
        ).astype(jnp.uint8)
        row = dict(
            feats,
            obs=obs.astype(jnp.float16),
            events=info["achievement_events"],
            done=done,
            death=info["death_done"] & done,
            end_reason=end_reason,
            hidden=hidden.astype(jnp.float16),
            action=action.astype(jnp.uint8),
        )
        return (net_params, next_state, next_obs, done, hidden, key), row

    @jax.jit
    def rollout_chunk(carry):
        return jax.lax.scan(step, carry, None, length=config.chunk_steps)

    def init(key, net_params):
        obs, env_state = vec_env.reset(key, params)
        hidden = ScannedGRU.initialize_carry(config.num_envs, config.hidden_size)
        # last_done=True resets the GRU on the first step.
        last_done = jnp.ones((config.num_envs,), dtype=bool)
        return (net_params, env_state, obs, last_done, hidden, key)

    return init, rollout_chunk


EPISODE_FIELDS = (
    "obs", "achievements", "events", "done", "death", "step",
    "vitals", "inventory", "distances", "light_level", "is_sleeping",
    "hidden", "action",
)


class ShardWriter:
    def __init__(self, output: Path, episodes_per_shard: int):
        self.output = output
        self.episodes_per_shard = episodes_per_shard
        self.pending = []
        self.shard_index = 0
        self.shards = []

    def add(self, episode):
        self.pending.append(episode)
        if len(self.pending) >= self.episodes_per_shard:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        lengths = np.array([len(e["step"]) for e in self.pending], dtype=np.int64)
        data = {k: np.concatenate([e[k] for e in self.pending]) for k in EPISODE_FIELDS}
        data["episode_id"] = np.concatenate(
            [np.full(len(e["step"]), e["episode_id"], np.int32) for e in self.pending]
        )
        data["episode_ids"] = np.array([e["episode_id"] for e in self.pending], np.int32)
        data["episode_offsets"] = np.concatenate([[0], np.cumsum(lengths)])
        data["episode_end_reason"] = np.array(
            [e["end_reason"] for e in self.pending], np.uint8
        )
        name = f"shard_{self.shard_index:04d}.npz"
        np.savez(self.output / name, **data)
        self.shards.append({"file": name, "episodes": len(self.pending),
                            "states": int(lengths.sum())})
        self.shard_index += 1
        self.pending = []


def collect(config: CollectConfig):
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob("shard_*.npz")):
        raise FileExistsError(f"{output} already holds shards")

    net_params = serialization.msgpack_restore(Path(config.checkpoint).read_bytes())
    init, rollout_chunk = build_rollout(config)
    carry = init(jax.random.PRNGKey(config.collect_seed), net_params)

    n = config.num_envs
    buffers = [{k: [] for k in EPISODE_FIELDS} for _ in range(n)]
    recording = np.ones(n, dtype=bool)
    in_progress = np.zeros(n, dtype=np.int64)
    completed_states = 0
    next_episode_id = 0
    episode_ids = np.arange(n, dtype=np.int64)
    next_episode_id = n
    writer = ShardWriter(output, config.episodes_per_shard)
    end_counts = {"death": 0, "time": 0, "idle": 0}
    started = time.time()
    chunks = 0

    while recording.any():
        carry, rows = rollout_chunk(carry)
        rows = jax.device_get(rows)  # each leaf: [T, N, ...]
        chunks += 1
        for e in range(n):
            done_e = rows["done"][:, e]
            cut_points = np.flatnonzero(done_e) + 1
            start = 0
            for cut in list(cut_points) + [None]:
                stop = config.chunk_steps if cut is None else cut
                if stop > start and recording[e]:
                    for k in EPISODE_FIELDS:
                        buffers[e][k].append(rows[k][start:stop, e])
                    in_progress[e] += stop - start
                if cut is None:
                    break
                # episode finished at row cut-1
                if recording[e]:
                    episode = {k: np.concatenate(v) for k, v in buffers[e].items()}
                    episode["episode_id"] = int(episode_ids[e])
                    reason = int(rows["end_reason"][cut - 1, e])
                    episode["end_reason"] = reason
                    end_counts[("death", "time", "idle")[reason]] += 1
                    writer.add(episode)
                    completed_states += len(episode["step"])
                buffers[e] = {k: [] for k in EPISODE_FIELDS}
                in_progress[e] = 0
                committed = completed_states + in_progress.sum()
                recording[e] = committed < config.target_states
                episode_ids[e] = next_episode_id
                next_episode_id += 1
                start = cut
        elapsed = time.time() - started
        print(
            f"[collect] chunk={chunks} completed_states={completed_states} "
            f"in_progress={int(in_progress.sum())} recording_envs={int(recording.sum())} "
            f"episodes={sum(end_counts.values())} ends={end_counts} "
            f"elapsed={elapsed:.0f}s",
            flush=True,
        )
    writer.flush()

    meta = {
        "config": asdict(config),
        "num_states": completed_states,
        "num_episodes": sum(end_counts.values()),
        "end_counts": end_counts,
        "shards": writer.shards,
        "elapsed_seconds": time.time() - started,
    }
    (output / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[collect] done: {completed_states} states, "
          f"{meta['num_episodes']} episodes -> {output}", flush=True)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for f in fields(CollectConfig):
        parser.add_argument(
            "--" + f.name.replace("_", "-"),
            type=(lambda s: s.lower() in ("1", "true", "yes")) if f.type in (bool, "bool") else type(f.default),
            default=f.default,
        )
    collect(CollectConfig(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
