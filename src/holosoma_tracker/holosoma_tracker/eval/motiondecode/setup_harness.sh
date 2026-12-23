#!/usr/bin/env bash
# Build the MotionDecode harness of the technical report on one Linux x86-64 machine (CPU only). Every pin is read from
# suites.json next to this script and every step is idempotent; README.md ("MotionDecode") lists the steps and options.
#
#   bash setup_harness.sh [target dir]          (default: ./sim2real)
#
# Requires git, uv, curl and python3. Then: POLICIES=... bash run_md.sh <target> <output dir> (see README.md).
set -euo pipefail

KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUITES="${KIT}/suites.json"
TARGET="$(mkdir -p "${1:-sim2real}" && cd "${1:-sim2real}" && pwd)"

# shellcheck source=../_pins.sh
source "${KIT}/../_pins.sh"
require_tools git uv curl python3

pin() {  # pin <python expression over the suites dict s>
  json_pin "${SUITES}" s "$1"
}

REPO="$(pin 's["harness"]["repository"]')"
PLANT_YAML="$(cd "${KIT}/../../.." && pwd)/$(pin 's["harness"]["plant_yaml"]["from"]')"
COMMIT="$(pin 's["harness"]["commit"]')"
GRAFT="$(pin 's["harness"]["graft_commit"]')"
EDITS="${KIT}/$(pin 's["harness"]["edits"]')"
SCORER_SRC="$(pin 's["harness"]["scorer"]["source"]')"
SCORER_DST="$(pin 's["harness"]["scorer"]["copy"]')"

check_sha256 "${EDITS}" "$(pin 's["harness"]["edits_sha256"]')" "$(basename "${EDITS}")"

echo "==> harness ${REPO} @ ${COMMIT}"
checkout_pinned "${TARGET}" "${REPO}" "${COMMIT}"
cd "${TARGET}"
if python3 "${KIT}/apply_harness_edits.py" "${EDITS}" . --check; then
  echo "    already patched"
else
  echo "==> grafts from ${GRAFT}"
  pin '"\n".join(s["harness"]["grafted_files"])' | while read -r rel; do git checkout "${GRAFT}" -- "${rel}"; done
  git show "${GRAFT}:${SCORER_SRC}" > "${SCORER_DST}"
  check_sha256 "${SCORER_DST}" "$(pin 's["harness"]["scorer"]["source_sha256"]')" "upstream scorer copy"
  echo "==> $(basename "${EDITS}")"
  python3 "${KIT}/apply_harness_edits.py" "${EDITS}" .
fi
pin '"\n".join(f"{path} {want}" for path, want in s["harness"]["grafted_files"].items())' \
  | while read -r rel want; do check_sha256 "${rel}" "${want}" "graft ${rel}"; done
check_sha256 "${SCORER_DST}" "$(pin 's["harness"]["scorer"]["patched_sha256"]')" "patched MotionDecode scorer"
cp "${PLANT_YAML}" "${TARGET}/$(pin 's["harness"]["plant_yaml"]["to"]')"
echo "    Model 15 plant yaml installed"

echo "==> environment (uv sync --frozen --extra inference-cpu)"
mkdir -p third_party/wheels  # a find-links directory of the harness's uv config, which must exist
uv sync --frozen --extra inference-cpu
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
