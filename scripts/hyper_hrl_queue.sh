#!/bin/bash
# Stage-3 selector runs: 8 arms x 3 seeds, 100M env steps each, one queue per GPU.
# usage: scripts/hyper_hrl_queue.sh GPU "ARM:SEED ARM:SEED ..."
cd /root/Craftax-SEA-Dynamic3
export CUDA_VISIBLE_DEVICES=$1 XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 PYTHONUNBUFFERED=1
unset LD_LIBRARY_PATH PYTHONPATH
for job in $2; do
  arm=${job%%:*}; seed=${job##*:}; name=hrl_${arm}_s${seed}
  if [ -f runs/hyper_hrl/$name/selector.msgpack ]; then echo "skip $name"; continue; fi
  rm -rf runs/hyper_hrl/$name
  ${PYTHON:-/root/miniconda3/envs/craftax/bin/python} -u -m craftax.hyper_hrl.train --arm $arm --seed $seed \
    --output runs/hyper_hrl/$name --total-timesteps 100000000 --log-interval 5 \
    --wandb-group abstraction_probe_ppo 2>&1 | grep -v dot_search_space > logs/abstraction_probe/$name.log
  echo "finished $name: $(tail -1 logs/abstraction_probe/$name.log)"
done
echo "QUEUE DONE gpu $1"
