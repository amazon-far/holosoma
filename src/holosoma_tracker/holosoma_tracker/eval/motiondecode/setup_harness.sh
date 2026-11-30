#!/usr/bin/env bash
# Build the MotionDecode harness of the technical report on one Linux x86-64 machine (CPU only).
#
#   bash setup_harness.sh [target dir]          (default: ./sim2real)
#
# Steps, each idempotent; every pin is read from suites.json next to this script:
#   1. clone github.com/EGalahad/sim2real and check out the harness commit;
#   2. graft two files from the second pinned commit of the same repository (the endpoint root metrics and the
#      MotionDecode split manifest) and copy its tracking scorer to compute_tracking_metrics_md.py; check all three;
#   3. apply sim2real_7fb055e_edits.json with apply_harness_edits.py (our changes: the Model 15 robot, the Holosoma
#      observation adapters, the MotionDecode-only failure switch of the scorer, trajectory fields; line-number edits
#      that carry only our text, every file checked by sha256 before and after) and install the Model 15 plant yaml
#      of this repository (holosoma_tracker/robots/g1_model15.yaml);
#   4. uv sync --frozen --extra inference-cpu (the harness's own lock file) and add huggingface_hub;
#   5. download the four MotionDecode splits at their pinned revisions into MD_DATA (default: md_data next to the
#      target dir; an MD_DATA you set is used as downloaded, without network), verify them clip by clip and install
#      them into the harness;
#   6. stage the SONIC release bundle (the control row); with HOLOSOMA_LOCAL / HOLOSOMA_LOCAL_FASTSAC /
#      HOLOSOMA_GLOBAL_MOCAP set to the released ONNX files, stage those bundles too;
#      BASELINES="all" (or a comma list) stages the baselines.
#
# Requires git, uv, curl and python3. Then:
#   POLICIES=... bash run_md.sh <target> <output dir> (see README.md).
set -euo pipefail

KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUITES="${KIT}/suites.json"
PLANT_YAML="$(cd "${KIT}/../.." && pwd)/robots/g1_model15.yaml"
TARGET="$(mkdir -p "${1:-sim2real}" && cd "${1:-sim2real}" && pwd)"

# shellcheck source=../_pins.sh
source "${KIT}/../_pins.sh"
require_tools git uv curl python3

pin() {  # pin <python expression over the suites dict s>
  json_pin "${SUITES}" s "$1"
}

REPO="$(pin 's["harness"]["repository"]')"
COMMIT="$(pin 's["harness"]["commit"]')"
GRAFT="$(pin 's["harness"]["graft_commit"]')"
EDITS="${KIT}/$(pin 's["harness"]["edits"]')"
SCORER_SRC="$(pin 's["harness"]["scorer"]["source"]')"
SCORER_DST="$(pin 's["harness"]["scorer"]["copy"]')"

check_sha256 "${EDITS}" "$(pin 's["harness"]["edits_sha256"]')" "$(basename "${EDITS}")"

echo "==> harness ${REPO} @ ${COMMIT}"
if [ ! -e "${TARGET}/.git" ]; then
  git clone "${REPO}" "${TARGET}"
fi
cd "${TARGET}"
if python3 "${KIT}/apply_harness_edits.py" "${EDITS}" . --check; then
  echo "    already patched"
else
  if [ "$(git rev-parse HEAD)" != "${COMMIT}" ]; then
    git fetch origin
    git checkout --detach "${COMMIT}"
  fi
  echo "==> grafts from ${GRAFT}"
  python3 - "${SUITES}" <<'PY' | while read -r rel; do git checkout "${GRAFT}" -- "${rel}"; done
import json, sys
print("\n".join(json.load(open(sys.argv[1]))["harness"]["grafted_files"]))
PY
  git show "${GRAFT}:${SCORER_SRC}" > "${SCORER_DST}"
  check_sha256 "${SCORER_DST}" "$(pin 's["harness"]["scorer"]["source_sha256"]')" "upstream scorer copy"
  echo "==> $(basename "${EDITS}")"
  python3 "${KIT}/apply_harness_edits.py" "${EDITS}" .
fi
python3 - "${SUITES}" <<'PY' | while read -r rel want; do check_sha256 "${rel}" "${want}" "graft ${rel}"; done
import json, sys
for path, want in json.load(open(sys.argv[1]))["harness"]["grafted_files"].items():
    print(path, want)
PY
check_sha256 "${SCORER_DST}" "$(pin 's["harness"]["scorer"]["patched_sha256"]')" "patched MotionDecode scorer"
cp "${PLANT_YAML}" "${TARGET}/$(pin 's["harness"]["plant_yaml"]["to"]')"
echo "    Model 15 plant yaml installed"

echo "==> environment (uv sync --frozen --extra inference-cpu)"
mkdir -p third_party/wheels
uv sync --frozen --extra inference-cpu
uv pip install --python .venv/bin/python huggingface_hub
.venv/bin/python -c "import mujoco, onnxruntime, sim2real; print('    mujoco', mujoco.__version__, 'onnxruntime', onnxruntime.__version__)"

echo "==> MotionDecode splits"
FETCH=(--harness "${TARGET}")
if [ -z "${MD_DATA:-}" ]; then
  MD_DATA="$(dirname "${TARGET}")/md_data"  # downloaded at the pinned revisions (resumes if interrupted)
  FETCH+=(--download)
fi
FETCH+=(--data "${MD_DATA}")
.venv/bin/python "${KIT}/fetch.py" "${FETCH[@]}"

echo "==> policy bundles"
STAGE=(--harness "${TARGET}" --baselines "${BASELINES:-sonic_release}")
[ -n "${HOLOSOMA_LOCAL:-}" ] && STAGE+=(--holosoma-local "${HOLOSOMA_LOCAL}")
[ -n "${HOLOSOMA_LOCAL_FASTSAC:-}" ] && STAGE+=(--holosoma-local-fastsac "${HOLOSOMA_LOCAL_FASTSAC}")
[ -n "${HOLOSOMA_GLOBAL_MOCAP:-}" ] && STAGE+=(--holosoma-global-mocap "${HOLOSOMA_GLOBAL_MOCAP}")
.venv/bin/python "${KIT}/stage_policies.py" "${STAGE[@]}"

echo "[OK] MotionDecode harness ready at ${TARGET}"
