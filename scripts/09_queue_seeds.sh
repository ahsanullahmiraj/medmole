#!/usr/bin/env bash
# Step 09: Repeat the key setups with seeds 1 and 2.

cd "$(dirname "$0")" || exit 1
export HF_HUB_OFFLINE=1

RUNS=(
  "--mode mole --balance 0 --route image"
  "--mode mole"
  "--mode lora"
  "--mode lora_per_task"
  "--mode mole_avg"
  "--mode mole --no_text"
  "--mode frozen"
)

for seed in 1 2; do
  for args in "${RUNS[@]}"; do
    echo "=================== $args --seed $seed ==================="
    for i in $(seq 1 20); do
      python 09_train.py $args --seed $seed --epochs 30 --resume && break
      echo "crashed, restarting in 60 s (try $i)"
      sleep 60
    done
  done
done
echo "queue finished"
