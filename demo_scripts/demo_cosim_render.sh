#!/usr/bin/env bash
# GPU co-simulation demo: MJWarp physics, with the overview camera rendered by a second simulator that the
# head starts from a launch file. The head writes the remote camera's frames to logs/cosim_demo/frames.
#
# usage: bash demo_scripts/demo_cosim_render.sh [isaaclab2|mjwarp] [seconds]
#   isaaclab2 (default) needs the hssim environment (scripts/setup_isaaclab2.sh); mjwarp only hsmujoco.
#   The run stops after <seconds> (default 120), as Ctrl+C would; Isaac Sim's first start can take minutes.

set -e

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
cd "$(dirname "$SCRIPT_DIR")"

RENDERER="${1:-isaaclab2}"
DURATION="${2:-120}"
case "$RENDERER" in
  isaacsim) RENDERER=isaaclab2 ;;
  isaaclab2 | mjwarp) ;;
  *)
    echo "usage: $0 [isaaclab2|mjwarp] [seconds]" >&2
    exit 2
    ;;
esac

OUT=logs/cosim_demo
rm -rf "$OUT"
mkdir -p "$OUT"

source scripts/source_mujoco_setup.sh

set +e
timeout --signal=INT "$DURATION" python -m holosoma.run_sim \
  simulator:mjwarp robot:g1-29dof terrain:terrain-locomotion-plane --training.num-envs 1 \
  --training.headless True \
  sensor.overview:overview --sensor.overview.remote cosim \
  plugin.cosim:cosim-render --plugin.cosim.peer "demo_scripts/cosim/${RENDERER}_renderer.yaml" \
  plugin.frames:frame-writer --plugin.frames.output-dir "$OUT/frames"
status=$?
set -e
# timeout exits 124 when it stopped the run, which is the expected end.
if [ "$status" -ne 0 ] && [ "$status" -ne 124 ]; then
  echo "Co-simulation demo failed ($status); renderer log: $OUT/renderer.log" >&2
  exit "$status"
fi
echo "Remote camera frames from the $RENDERER renderer: $OUT/frames (renderer log: $OUT/renderer.log)"
