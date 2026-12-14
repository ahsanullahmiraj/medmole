#!/usr/bin/env bash
# Step 09: Run the commands listed in 09_queue_extra.txt one by one, and wait for new ones.

cd "$(dirname "$0")" || exit 1
export HF_HUB_OFFLINE=1
LIST=09_queue_extra.txt
DONE=09_queue_extra.done
FAILED=09_queue_extra.failed
touch "$LIST" "$DONE"

while true; do
  next=""
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%$'\r'}"
    [[ -z "${line//[[:space:]]/}" || "$line" =~ ^[[:space:]]*# ]] && continue
    if ! grep -Fxq -- "$line" "$DONE"; then next="$line"; break; fi
  done < "$LIST"

  if [ -z "$next" ]; then
    echo "$(date '+%m-%d %H:%M')  nothing left in $LIST; checking again in 5 min"
    sleep 300
    continue
  fi

  echo "=================== $(date '+%m-%d %H:%M')  $next ==================="
  ok=0
  for i in $(seq 1 20); do
    if bash -c "$next"; then ok=1; break; fi
    echo "$(date '+%m-%d %H:%M')  failed, retrying in 60 s (try $i of 20)"
    sleep 60
  done
  echo "$next" >> "$DONE"
  if [ "$ok" = 1 ]; then
    echo "$(date '+%m-%d %H:%M')  finished: $next"
  else
    echo "$(date '+%m-%d %H:%M')  gave up: $next" | tee -a "$FAILED"
  fi
done
