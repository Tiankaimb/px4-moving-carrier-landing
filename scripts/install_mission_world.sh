#!/usr/bin/env bash
set -euo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
GZ="$PX4_DIR/Tools/simulation/gz"
cp "$PROJ/worlds/traffic_mission.sdf" "$GZ/worlds/traffic_mission.sdf"
echo "installed traffic_mission.sdf to $GZ/worlds"
