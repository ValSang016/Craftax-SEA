#!/bin/bash
cd /root/Craftax-SEA-Dynamic3
export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1
unset LD_LIBRARY_PATH PYTHONPATH
/root/miniconda3/envs/craftax/bin/python -u -m craftax.abstraction_probe.collect \
  --checkpoint runs/abstraction_probe/ppo_rnn_flat_s0/base_policy.msgpack \
  --output-dir /data/craftax/abstraction_probe/ppo_rnn_flat_s0_5M \
  --collect-seed 2000 --target-states 5000000 --num-envs 256 \
  2>&1 | tee logs/abstraction_probe/abs_collect_5M.log
