#!/usr/bin/env bash
# One-command single trial: start fresh traffic_mission SITL, run one mission, stop sim.
# Usage: bash scripts/run_single_trial.sh [controller] [run_name] [yolo_period]
#   controller: original | mpcc        (default original)
#   run_name:   results/runs/<run_name> (default auto)
#   yolo_period: 1 (default; per-frame YOLO) or 3 (periodic YOLO + KCF every frame)
# Optional env:
#   PX4_DIR (default $HOME/PX4-Autopilot), LP_NUM_THREADS (default 8),
#   SIM_WAIT (default 7 s; run_mission itself waits for topics/armable), HEADLESS (default 1)
# World shadow setting: shadowless world is used by default for fast software rendering
# (see scripts/make_mission_world.py; run `python3 scripts/make_mission_world.py` + install).
set -uo pipefail
CONTROLLER="${1:-original}"
RUN_NAME="${2:-${CONTROLLER}_$(date +%H%M%S)}"
YOLO_PERIOD="${3:-1}"
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
LOG_DIR="${TMPDIR:-/tmp}"
SIM_LOG="$LOG_DIR/vehicle_run_${RUN_NAME}.log"
MISSION_LOG="$PROJ/results/${RUN_NAME}.log"
LP_THREADS="${LP_NUM_THREADS:-8}"

mkdir -p "$PROJ/results"
cleanup() {
  # Trials are independent; after the mission has written its summary/closed CSV we
  # can terminate the simulator hard to keep batch turnaround short.
  pkill -KILL -x px4 2>/dev/null || true
  pkill -KILL -x ruby 2>/dev/null || true
  pkill -KILL -x mavsdk_server 2>/dev/null || true
  for _ in $(seq 1 16); do
    if ! pgrep -x px4 >/dev/null 2>&1 && ! pgrep -x ruby >/dev/null 2>&1; then
      break
    fi
    sleep 0.5
  done
  sleep 0.5
}
trap cleanup EXIT
cleanup

echo "[$(date +%T)] launching PX4 SITL (traffic_mission, LP_NUM_THREADS=$LP_THREADS) ..."
(
  cd "$PX4_DIR"
  LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS="$LP_THREADS" vblank_mode=0 \
    HEADLESS="${HEADLESS:-1}" PX4_GZ_WORLD=traffic_mission PX4_GZ_MODEL_POSE=0,0,0.428 \
    timeout -s INT 1800 make px4_sitl gz_x500_mono_cam_down > "$SIM_LOG" 2>&1
) &
SIM_WRAPPER=$!
sleep "${SIM_WAIT:-7}"

echo "[$(date +%T)] mission: controller=$CONTROLLER run=$RUN_NAME yolo_period=$YOLO_PERIOD"
cd "$PROJ"
OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" OMP_WAIT_POLICY=PASSIVE \
  timeout 240 python3 -W ignore -u scripts/run_mission.py \
  --controller "$CONTROLLER" --yolo-period="$YOLO_PERIOD" --run-name "$RUN_NAME" \
  > "$MISSION_LOG" 2>&1
RC=$?
echo "[$(date +%T)] mission exit code: $RC (log: $MISSION_LOG)"
grep -aE 'TARGET ACQUIRED|LOCK STABLE|TERMINAL|TOUCHDOWN|POWERED RIDE|UNPOWERED RIDE|MISSION_END|Traceback|Error' "$MISSION_LOG" | tail -12 || true

echo "[$(date +%T)] stopping simulation ..."
cleanup
wait "$SIM_WRAPPER" 2>/dev/null || true
exit "$RC"
