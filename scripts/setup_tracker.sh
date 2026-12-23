#!/usr/bin/env bash
# Run after activating a Holosoma simulator environment (which supplies torch).
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
ROOT_DIR=$(dirname "$SCRIPT_DIR")
python -c 'import sys; sys.exit("Tracker setup requires Python >=3.10") if sys.version_info < (3, 10) else None'
# The conda and IsaacSim environments have pip; the uv environments (setup_*_via_uv.sh) have none, so use uv there.
if python -m pip --version &>/dev/null; then
  INSTALL=(python -m pip install)
elif command -v uv &>/dev/null; then
  INSTALL=(uv pip install --python "$(command -v python)")
else
  echo "Error: $(command -v python) has no pip, and uv is not installed" >&2
  exit 1
fi
# Install core, inference and tracker together (editable), so the tracker runs against the core in this checkout.
# Extra pip options (e.g. --constraint) are forwarded to the active environment.
"${INSTALL[@]}" "$@" \
    -e "$ROOT_DIR/src/holosoma" \
    -e "$ROOT_DIR/src/holosoma_inference" \
    -e "$ROOT_DIR/src/holosoma_tracker[data]"
