#!/usr/bin/env bash
# Step 09: Train the two MedMoLE v2 variants with seed 0.

cd "$(dirname "$0")" || exit 1
export HF_HUB_OFFLINE=1

RUNS=(
  "--mode mole --balance 0"
  "--mode mole --balance 0 --route image"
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
