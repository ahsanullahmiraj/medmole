#!/usr/bin/env bash
# Step 09: Train the main setups with seed 0 (30 epochs each, resumes after a crash).

cd "$(dirname "$0")" || exit 1
export HF_HUB_OFFLINE=1

RUNS=(
  "--mode frozen"
  "--mode mole --no_text"
  "--mode lora --rank 32"
  "--mode lora_per_task"
  "--mode mole_avg"
  "--mode lora"
)

for args in "${RUNS[@]}"; do
  echo "=================== $args ==================="
  for i in $(seq 1 20); do
    python 09_train.py $args --epochs 30 --resume && break
    echo "crashed, restarting in 60 s (try $i)"
    sleep 60
  done
done
echo "queue finished"
