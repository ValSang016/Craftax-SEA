"""Configuration for the abstraction probe (collection + labels)."""

from __future__ import annotations

from dataclasses import dataclass

from craftax.craftax_classic.constants import Achievement, BlockType

NUM_ACHIEVEMENTS = len(Achievement)  # 22
ACHIEVEMENT_NAMES = tuple(a.name.lower() for a in Achievement)

# Segment-target classes: 22 achievements, then death, then none.
DEATH_CLASS = NUM_ACHIEVEMENTS
NONE_CLASS = NUM_ACHIEVEMENTS + 1
NUM_SEGMENT_CLASSES = NUM_ACHIEVEMENTS + 2
SEGMENT_CLASS_NAMES = ACHIEVEMENT_NAMES + ("death", "none")

# Analysis-only distance features (never used as model input or label).
MOB_NAMES = ("zombie", "cow", "skeleton", "arrow")
DISTANCE_BLOCKS = (
    BlockType.WATER,
    BlockType.TREE,
    BlockType.STONE,
    BlockType.COAL,
    BlockType.IRON,
    BlockType.DIAMOND,
    BlockType.LAVA,
    BlockType.CRAFTING_TABLE,
    BlockType.FURNACE,
    BlockType.PLANT,
    BlockType.RIPE_PLANT,
)
DISTANCE_NAMES = MOB_NAMES + tuple(b.name.lower() for b in DISTANCE_BLOCKS)
# Manhattan distance is clipped to this value; it also marks "absent".
DISTANCE_CLIP = 32
DISTANCE_ABSENT = 255

VITAL_NAMES = ("health", "food", "drink", "energy")
INVENTORY_NAMES = (
    "wood", "stone", "coal", "iron", "diamond", "sapling",
    "wood_pickaxe", "stone_pickaxe", "iron_pickaxe",
    "wood_sword", "stone_sword", "iron_sword",
)


@dataclass(frozen=True)
class CollectConfig:
    checkpoint: str = "runs/abstraction_probe/ppo_rnn_flat_s0/base_policy.msgpack"
    output_dir: str = "/data/craftax/abstraction_probe/ppo_rnn_flat_s0"
    # Collection seed; PPO training used PRNGKey(0) for its worlds.
    collect_seed: int = 1000
    target_states: int = 1_000_000
    num_envs: int = 256
    chunk_steps: int = 256
    hidden_size: int = 256
    # Env: identical to the PPO training env (mortal, SEA combat).
    mortal: bool = True
    combat: str = "sea"
    health_reward_coef: float = 0.1
    idle_timeout: int = 10_000
    episodes_per_shard: int = 64


@dataclass(frozen=True)
class LabelConfig:
    cap: int = 50
    window: int = 300
