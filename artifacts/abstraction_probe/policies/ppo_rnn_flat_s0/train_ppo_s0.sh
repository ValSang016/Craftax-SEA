#!/bin/bash
cd /root/Craftax-SEA-Dynamic3
export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.90 PYTHONUNBUFFERED=1
unset LD_LIBRARY_PATH PYTHONPATH
/root/miniconda3/envs/craftax/bin/python -u -m craftax.sea.train \
  --symbolic-debug --base-only --mortal --health-reward-coef 0.1 --idle-timeout 10000 \
  --base-timesteps 200000000 --seed 0 --log-interval 10 \
  --output runs/abstraction_probe/ppo_rnn_flat_s0 \
  --wandb --wandb-project craftax-sea-dynamic-planner --wandb-entity zaezae01 --wandb-group abstraction_probe_ppo \
  --wandb-name ppo_rnn_flat_mortal_h0.1_200M_s0 \
  2>&1 | tee logs/abstraction_probe/ppo_rnn_flat_s0.log
