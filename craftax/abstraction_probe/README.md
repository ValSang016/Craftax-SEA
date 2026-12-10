# Abstraction probe: flat PPO-RNN trajectories → VQ contexts

## Data
Path: `/data/craftax/abstraction_probe/ppo_rnn_flat_s0/`
(collected by `python -m craftax.abstraction_probe.collect`, labels by
`python -m craftax.abstraction_probe.labels <dir> --cap 50 --window 300`).

- Policy: flat PPO-RNN seed 0, 200M steps
  (`runs/abstraction_probe/ppo_rnn_flat_s0/base_policy.msgpack`), frozen,
  **stochastic** action sampling. No HRL / options / goals.
- Env: SEA Craftax-Classic symbolic, mortal, SEA combat, health coef 0.1,
  idle timeout 10000 (same as PPO training). Collection seed 1000 (training used 0).
- 1,073,763 states, 2,408 complete episodes (all ended by death).

### Files
- `meta.json` — collection config, counts, shard list.
- `shard_XXXX.npz` — 64 episodes per shard, rows concatenated in time order.
- `shard_XXXX_labels_cap50_H300.npz` — labels aligned row-by-row with the shard.
- `label_summary_cap50_H300.json` — segment length distribution etc.

Row `t` = state `s_t` the policy saw + the transition `s_t → s_{t+1}`.

### shard fields
Model input / target (allowed for training):
| field | shape/dtype | meaning |
|---|---|---|
| obs | [N,1345] f16 | symbolic obs s_t |
| achievements | [N,22] bool | c_t, achievements unlocked before acting |
| events | [N,22] bool | achievement events of this transition (repeats included) |
| done | [N] bool | episode ended on this transition |
| death | [N] bool | ended by death on this transition |
| episode_id, step | [N] int32 | episode id, env timestep of s_t |
| episode_ids, episode_offsets, episode_end_reason | per episode | 0 death, 1 time limit, 2 idle |

Analysis only (never model input or label):
| field | shape | meaning |
|---|---|---|
| vitals | [N,4] u8 | health, food, drink, energy |
| inventory | [N,12] u8 | wood, stone, coal, iron, diamond, sapling, wood/stone/iron pickaxe, wood/stone/iron sword |
| distances | [N,15] u8 | min Manhattan distance on full 64×64 map to zombie, cow, skeleton, arrow, water, tree, stone, coal, iron, diamond, lava, crafting_table, furnace, plant, ripe_plant; clipped at 32; 255 = absent |
| light_level | [N] f16 | day/night (night = < 0.5) |
| is_sleeping | [N] bool | |

Baseline only: `hidden` [N,256] f16 (GRU state after reading s_t; k-means
baseline), `action` [N] u8.

### label fields (cap=50, H=300)
| field | meaning |
|---|---|
| seg_y [N,24] | next event one-hot (22 achievements, death, none); soft if several events co-occur (none in this data) |
| seg_y_valid | row has a usable segment target |
| seg_tau, seg_tau_valid | steps to next event/death; invalid (censored) when > cap |
| g_prev [N,23] | previous event multi-hot (22) + start flag |
| win_y [N,22], win_tau | event j within the next H steps, first-occurrence offset |
| win_death | death within H steps |
| win_valid | not censored by a non-death episode end |

## Model / runs
`python -m craftax.abstraction_probe.train --variant {base,no_mask,vq_with_c,no_tau,window_H300,kmeans,gprev_mask} --K 16 --code-dim 16 --seed 0`
Outputs: `runs/abstraction_probe/vq/{run}/` (metrics.json, code_summary.json,
test_codes.npy, mask_sigmoid.npy, params.msgpack). Queue:
`scripts/abstraction_probe/run_queue.py`; aggregate:
`scripts/abstraction_probe/aggregate.py`. Split is by episode 8/1/1 with a
fixed seed (12345), so test rows are shared across runs.
