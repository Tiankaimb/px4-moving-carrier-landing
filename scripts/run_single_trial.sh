#!/usr/bin/env bash
# One-command single trial: start fresh traffic_mission SITL, run one mission, stop sim.
# Usage: bash scripts/run_single_trial.sh [controller] [run_name] [yolo_period]
#   controller: original | mpcc        (default mpcc)
#   run_name:   results/runs/<run_name> (default auto)
#   yolo_period: 1 (default; per-frame YOLO) or 3 (periodic YOLO + KCF every frame)
# Optional env: PX4_DIR (default $HOME/PX4-Autopilot), LIBGL_ALWAYS_SOFTWARE=1
set -euo pipefail
CONTROLLER="${1:-mpcc}"
RUN_NAME="${2:-${CONTROLLER}_$(date +%H%M%S)}"
YOLO_PERIOD="${3:-1}"
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
LOG_DIR="${TMPDIR:-/tmp}"
SIM_LOG="$LOG_DIR/vehicle_run_${RUN_NAME}.log"
MISSION_LOG="$PROJ/results/${RUN_NAME}.log"

mkdir -p "$PROJ/results"
cleanup() {
  pkill -INT -x px4 2>/dev/null || true
  sleep 2
  pkill -TERM -x ruby 2>/dev/null || true
  sleep 2
  pkill -KILL -x ruby 2>/dev/null || true
  pkill -KILL -x mavsdk_server 2>/dev/null || true
}
trap cleanup EXIT
cleanup
sleep 1

echo "[1/3] launching PX4 SITL (traffic_mission) ..."
(
  cd "$PX4_DIR"
  LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe HEADLESS="${HEADLESS:-1}" \
    PX4_GZ_WORLD=traffic_mission PX4_GZ_MODEL_POSE=0,0,0.428 \
    timeout -s INT 1800 make px4_sitl gz_x500_mono_cam_down > "$SIM_LOG" 2>&1
) &
SIM_WRAPPER=$!
sleep "${SIM_WAIT:-18}"

echo "[2/3] running mission: controller=$CONTROLLER run=$RUN_NAME yolo_period=$YOLO_PERIOD"
cd "$PROJ"
set +e
OMP_WAIT_POLICY=PASSIVE timeout 340 python3 -W ignore -u scripts/run_mission.py \
  --controller "$CONTROLLER" --yolo-period="$YOLO_PERIOD" --run-name "$RUN_NAME" \
  > "$MISSION_LOG" 2>&1
RC=$?
set -e
echo "mission exit code: $RC (log: $MISSION_LOG)"
grep -aE 'TARGET ACQUIRED|LOCK STABLE|TERMINAL|TOUCHDOWN|POWERED RIDE|UNPOWERED RIDE|MISSION_END|Traceback|Error' "$MISSION_LOG" | tail -15 || true

echo "[3/3] stopping simulation ..."
cleanup
wait "$SIM_WRAPPER" 2>/dev/null || true
exit "$RC"
