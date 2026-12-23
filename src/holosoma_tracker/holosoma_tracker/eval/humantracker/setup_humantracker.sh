#!/usr/bin/env bash
# Set up the HumanTracker harness for the Holosoma board on one Linux x86-64 machine (CPU is enough). Every pin is read
# from contract.json next to this script and every step is idempotent; README.md ("HumanTracker") lists the steps.
# SKIP_SONIC=1 skips the SONIC download.
#
#   bash setup_humantracker.sh [target dir]        (default: ./HumanTracker)
#
# Requires git, uv and python3. Then run and score the board as README.md shows.
set -euo pipefail

KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONTRACT="${KIT}/contract.json"
TARGET="$(mkdir -p "${1:-HumanTracker}" && cd "${1:-HumanTracker}" && pwd)"

# shellcheck source=../_pins.sh
source "${KIT}/../_pins.sh"
require_tools git uv python3

pin() {  # pin <python expression over the contract dict c>
  json_pin "${CONTRACT}" c "$1"
}

REPO_URL="$(pin 'c["benchmark"]["repo"]')"
COMMIT="$(pin 'c["benchmark"]["harness_commit"]')"
PATCH="${KIT}/$(pin 'c["benchmark"]["harness_patch"]')"
DATASET="$(pin 'c["benchmark"]["dataset"]')"            # hf://datasets/<repo>@<revision>/motions
DATASET_REPO="${DATASET#hf://datasets/}"
DATASET_REPO="${DATASET_REPO%%@*}"
DATASET_REVISION="${DATASET#*@}"
DATASET_REVISION="${DATASET_REVISION%%/*}"

check_sha256 "${PATCH}" "$(pin 'c["benchmark"]["harness_patch_sha256"]')" "$(basename "${PATCH}")"

echo "==> harness ${REPO_URL} @ ${COMMIT}"
checkout_pinned "${TARGET}" "${REPO_URL}" "${COMMIT}"
if git -C "${TARGET}" apply --reverse --check "${PATCH}" 2>/dev/null; then
  echo "    patch already applied"
else
  git -C "${TARGET}" apply --check "${PATCH}" 2>/dev/null || {
    echo "[FAIL] the patch does not apply over ${TARGET} (set up by another kit version?); use a new target" >&2
    exit 1
  }
  git -C "${TARGET}" apply "${PATCH}"
  echo "    patch applied"
fi
cp "${KIT}/holosoma_contract.py" "${TARGET}/src/humantracker/eval/backends/holosoma_contract.py"

echo "==> environment (uv sync --frozen)"
(cd "${TARGET}" && uv sync --frozen)
HF="${TARGET}/.venv/bin/hf"

echo "==> test split ${DATASET_REPO} @ ${DATASET_REVISION}"
"${HF}" download "${DATASET_REPO}" --repo-type dataset --revision "${DATASET_REVISION}" \
  --include 'motions/*' --local-dir "${TARGET}/ht_data"
check_sha256 "${TARGET}/ht_data/$(pin 'c["test_split"]["test_json"]')" "$(pin 'c["test_split"]["test_json_sha256"]')" \
  "test.json"
python3 - "${TARGET}/ht_data/motions" "$(pin 'c["test_split"]["count"]')" <<'PY'
import json, sys
from pathlib import Path

root, expected = Path(sys.argv[1]), int(sys.argv[2])
items = json.loads((root / "test.json").read_text())
missing = [item["path"] for item in items if not (root / item["path"]).is_file()]
if len(items) != expected or missing:
    sys.exit(f"[FAIL] test.json lists {len(items)} clips (expected {expected}); {len(missing)} files missing")
print(f"    {len(items)} test clips present")
PY
check_sha256 "${TARGET}/$(pin 'c["benchmark"]["scene_mjcf"]')" "$(pin 'c["benchmark"]["scene_mjcf_sha256"]')" "scene MJCF"
check_sha256 "${TARGET}/$(pin 'c["benchmark"]["robot_mjcf"]')" "$(pin 'c["benchmark"]["robot_mjcf_sha256"]')" "robot MJCF"
check_sha256 "${TARGET}/$(pin 'c["benchmark"]["reward_model"]')" "$(pin 'c["benchmark"]["reward_model_sha256"]')" \
  "HumanScore weights"

if [ "${SKIP_SONIC:-0}" != 1 ]; then
  SONIC_REPO="$(pin 'c["sonic"]["repo_id"]')"
  SONIC_REVISION="$(pin 'c["sonic"]["revision"]')"
  echo "==> SONIC ${SONIC_REPO} @ ${SONIC_REVISION}"
  RAW="${TARGET}/checkpoints/sonic/hf"
  "${HF}" download "${SONIC_REPO}" model_encoder.onnx model_decoder.onnx \
    sonic_v1_1/model_encoder.onnx sonic_v1_1/model_decoder.onnx \
    --revision "${SONIC_REVISION}" --local-dir "${RAW}"
  for name in release v1_1; do
    sub="$(pin "c['sonic']['policies']['${name}']['dir']")"
    dst="${TARGET}/checkpoints/sonic/${name}"
    mkdir -p "${dst}"
    for part in encoder decoder; do
      src="${RAW}/${sub:+${sub}/}model_${part}.onnx"
      check_sha256 "${src}" "$(pin "c['sonic']['policies']['${name}']['${part}_sha256']")" "SONIC ${name} ${part}"
      ln -sf "${src}" "${dst}/model_${part}.onnx"
    done
  done
fi

echo "[OK] HumanTracker harness ready at ${TARGET}"
