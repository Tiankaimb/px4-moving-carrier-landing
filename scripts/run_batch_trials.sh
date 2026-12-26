#!/usr/bin/env bash
# Run N repeated closed-loop trials for one controller, each starting a fresh SITL instance.
# Usage: bash scripts/run_batch_trials.sh [controller] [num_trials] [prefix] [start_index]
#   e.g. bash scripts/run_batch_trials.sh original 25 trials_original 1
#        bash scripts/run_batch_trials.sh mpcc     25 trials_mpcc     1
# Each trial writes results/runs/<prefix>_NN/{log.csv,summary_raw.json,config.json}.
# Batch progress is appended to results/batch_<prefix>.log. Existing completed trials are skipped.
set -uo pipefail
METHOD="${1:-original}"
NUM="${2:-25}"
PREFIX="${3:-trials_${METHOD}}"
START="${4:-1}"
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BATCH_LOG="$PROJ/results/batch_${PREFIX}.log"
mkdir -p "$PROJ/results/runs"
echo "=== BATCH start $(date '+%F %T') method=$METHOD n=$NUM prefix=$PREFIX ===" | tee -a "$BATCH_LOG"
for idx in $(seq "$START" $((START + NUM - 1))); do
  run="$(printf '%s_%02d' "$PREFIX" "$idx")"
  if [ -f "$PROJ/results/runs/$run/summary_raw.json" ]; then
    echo "[$(date +%T)] skip existing $run" | tee -a "$BATCH_LOG"
    continue
  fi
  echo "[$(date +%T)] ===== trial $run =====" | tee -a "$BATCH_LOG"
  attempt=1
  while [ "$attempt" -le 3 ]; do
    bash "$PROJ/scripts/run_single_trial.sh" "$METHOD" "$run" "${YOLO_PERIOD:-1}" >> "$BATCH_LOG" 2>&1
    rc=$?
    outcome=""
    if [ -f "$PROJ/results/runs/$run/summary_raw.json" ]; then
      outcome=$(python3 - "$PROJ/results/runs/$run/summary_raw.json" <<'EOF'
import json,sys
print(json.load(open(sys.argv[1])).get("outcome",""))
EOF
)
    fi
    # PX4/EKF occasionally boots with a wrong initial yaw (preflight anomaly, not a
    # controller failure).  Keep the failed-attempt log in results/diagnostics and
    # retry with a fresh SITL instance (max 3 attempts).
    if [ -z "$outcome" ] || [ "$outcome" = "failed_preflight" ]; then
      mkdir -p "$PROJ/results/diagnostics"
      ts="$(date +%H%M%S)"
      [ -f "$PROJ/results/${run}.log" ] && cp "$PROJ/results/${run}.log" "$PROJ/results/diagnostics/${run}_preflight_attempt${attempt}_${ts}.log"
      [ -f "$PROJ/results/runs/$run/log.csv" ] && cp "$PROJ/results/runs/$run/log.csv" "$PROJ/results/diagnostics/${run}_preflight_attempt${attempt}_${ts}_log.csv"
      [ -f "$PROJ/results/runs/$run/summary_raw.json" ] && cp "$PROJ/results/runs/$run/summary_raw.json" "$PROJ/results/diagnostics/${run}_preflight_attempt${attempt}_${ts}_summary.json"
      rm -rf "$PROJ/results/runs/$run" "$PROJ/results/${run}.log"
      echo "[$(date +%T)] PREFLIGHT/NO_SUMMARY retry $run attempt=$attempt (archived in results/diagnostics)" | tee -a "$BATCH_LOG"
      attempt=$((attempt + 1))
      sleep 1
      continue
    fi
    break
  done
  if [ -f "$PROJ/results/runs/$run/summary_raw.json" ]; then
    python3 - "$PROJ/results/runs/$run/summary_raw.json" <<'EOF' | tee -a "$BATCH_LOG"
import json,sys
s=json.load(open(sys.argv[1]))
print("RESULT %s outcome=%s success=%s final_hdist=%.4f final_h=%.4f touchdown=%.2f" % (s.get("run_name"),s.get("outcome"),s.get("success"),s.get("final_gt_hdist_m",-1),s.get("final_h_true_m",-1),s.get("t_touchdown_sim_s") or -1))
EOF
  else
    echo "RESULT $run FAILED_NO_SUMMARY rc=$rc" | tee -a "$BATCH_LOG"
  fi
done
echo "=== BATCH done $(date '+%F %T') prefix=$PREFIX ===" | tee -a "$BATCH_LOG"
