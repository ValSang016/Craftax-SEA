"""Goal candidates from the mined precondition hypergraph.

Stage 1 (``scripts/abstraction_probe/preconditions.py``) mined directed
hyperedges {conditions} -> achievement.  An option (a goal handed to the
worker) can be started when the *state-carried* conditions hold: inventory
counts, tools and sleeping.  Adjacency / near-table conditions are not used:
the worker walks there itself.  Only conditions that the game rules confirm
are kept; the six PPO habits stage 1 found (e.g. stone_sword before fighting)
are dropped.

wake_up: the mined condition is "sleeping" (true at the event).  For an option
the reachable condition is "sleeping or energy < 9" (sleeping is only possible
below 9 energy), otherwise the selector could never command sleep.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from craftax.sea.metrics import ACHIEVEMENT_NAMES

INV0 = 1323  # 12 inventory columns, value / 10
VITALS0 = 1335  # health, food, drink, energy (value / 10)
SLEEP_COL = 1344
INVENTORY = ("wood", "stone", "coal", "iron", "diamond", "sapling",
             "wood_pickaxe", "stone_pickaxe", "iron_pickaxe",
             "wood_sword", "stone_sword", "iron_sword")
VITALS = ("health", "food", "drink", "energy")

CONDITIONS = {
    "place_table": [("wood", 2)],
    "make_wood_pickaxe": [("wood", 1)],
    "make_wood_sword": [("wood", 1)],
    "place_plant": [("sapling", 1)],
    "collect_stone": [("wood_pickaxe", 1)],
    "collect_coal": [("wood_pickaxe", 1)],
    "place_stone": [("stone", 1)],
    "place_furnace": [("stone", 1)],
    "make_stone_pickaxe": [("wood", 1), ("stone", 1)],
    "make_stone_sword": [("wood", 1), ("stone", 1)],
    "collect_iron": [("stone_pickaxe", 1)],
    "collect_diamond": [("iron_pickaxe", 1)],
    "make_iron_pickaxe": [("wood", 1), ("stone", 1), ("coal", 1), ("iron", 1)],
    "make_iron_sword": [("wood", 1), ("stone", 1), ("coal", 1), ("iron", 1)],
}


def _threshold_table():
    table = np.zeros((len(ACHIEVEMENT_NAMES), len(INVENTORY)), np.int32)
    for name, conds in CONDITIONS.items():
        for item, k in conds:
            table[ACHIEVEMENT_NAMES.index(name), INVENTORY.index(item)] = k
    return table


THRESHOLDS = _threshold_table()  # [22, 12]; 0 = no condition
WAKE_UP = ACHIEVEMENT_NAMES.index("wake_up")


def inventory(obs):
    return jnp.rint(obs[..., INV0:INV0 + 12] * 10.0)


def vitals(obs):
    return jnp.rint(obs[..., VITALS0:VITALS0 + 4] * 10.0)


def hypergraph_mask(obs):
    """[..., 22] bool: every state-carried condition of the goal holds."""
    inv = inventory(obs)
    ok = jnp.all(inv[..., None, :] >= jnp.asarray(THRESHOLDS), axis=-1)
    sleeping = obs[..., SLEEP_COL] > 0.5
    energy_low = vitals(obs)[..., 3] < 9
    return ok.at[..., WAKE_UP].set(sleeping | energy_low)


def with_fallback(feasible, remaining):
    """``feasible & remaining``; if empty, ``remaining``; if empty, all goals."""
    cand = feasible & remaining
    any_cand = cand.any(-1, keepdims=True)
    any_rem = remaining.any(-1, keepdims=True)
    return jnp.where(any_cand, cand, jnp.where(any_rem, remaining, jnp.ones_like(remaining)))


__all__ = ["CONDITIONS", "THRESHOLDS", "hypergraph_mask", "inventory", "vitals", "with_fallback"]
