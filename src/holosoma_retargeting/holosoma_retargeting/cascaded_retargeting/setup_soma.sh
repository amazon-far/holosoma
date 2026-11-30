#!/usr/bin/env bash
# Fetch NVIDIA soma-retargeter at the pinned commit: the G1 IK map and the human-to-G1 joint scales and offsets that the
# GMR solve of holosoma_retargeting.cascaded_retargeting reads at run time. Nothing of soma-retargeter ships with this
# package except the zero-pose joint frames we computed from it (zero_pose_frames.py); the checkout is used unmodified.
#
#   bash setup_soma.sh [target dir]        (default: ./soma-retargeter)
#
# soma-retargeter is NVIDIA's, under the Apache License 2.0 of its repository. Requires git. Afterwards:
#   holosoma-retarget-cascaded --input <packages> --output g1_clips --workers 32 --soma-retargeter <target>
set -euo pipefail

TARGET="$(mkdir -p "${1:-soma-retargeter}" && cd "${1:-soma-retargeter}" && pwd)"
REPO_URL="https://github.com/NVIDIA/soma-retargeter.git"
COMMIT="b3ef2708d84bfd1314ddb52d0db6c9c211df1f57"

command -v git >/dev/null 2>&1 || { echo "[FAIL] git is required" >&2; exit 1; }

echo "soma-retargeter ${COMMIT} in ${TARGET}"
if [ ! -d "${TARGET}/.git" ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone -q "${REPO_URL}" "${TARGET}"
fi
if [ "$(git -C "${TARGET}" rev-parse HEAD)" != "${COMMIT}" ]; then
  GIT_LFS_SKIP_SMUDGE=1 git -C "${TARGET}" checkout -q --detach "${COMMIT}"
fi
if [ -n "$(git -C "${TARGET}" status --porcelain --untracked-files=no)" ]; then
  echo "[FAIL] ${TARGET} has local changes; the tables must come from the unmodified commit" >&2
  exit 1
fi
echo "done: --soma-retargeter ${TARGET} (or HOLOSOMA_SOMA_RETARGETER=${TARGET})"
