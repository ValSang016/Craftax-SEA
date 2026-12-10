#!/bin/bash
cd /root/Craftax-SEA-Dynamic3
export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 PYTHONUNBUFFERED=1
unset LD_LIBRARY_PATH PYTHONPATH
for arm in H4J H5 H4P H0; do
  rm -rf runs/hyper_hrl/smoke_$arm
  ${PYTHON:-/root/miniconda3/envs/craftax/bin/python} -u -m craftax.hyper_hrl.train --arm $arm --seed 0 \
    --output runs/hyper_hrl/smoke_$arm --total-timesteps 2621440 --num-envs 1024 --num-steps 256 \
    --log-interval 2 --no-wandb || echo "SMOKE FAILED $arm"
done
echo SMOKE DONE
