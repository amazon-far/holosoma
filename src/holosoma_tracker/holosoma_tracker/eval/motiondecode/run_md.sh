#!/usr/bin/env bash
# MotionDecode rollouts and MD-only scoring in the patched harness (setup_harness.sh builds it).
#
#   POLICIES="holosoma_local=checkpoints/holosoma/holosoma_local/policy.yaml ..." \
#     bash run_md.sh <harness dir> <output dir>
#
# Protocol: --robot g1-model15 (the Model 15 plant), seed 0, the full horizon of every clip (rollouts always run to
# the last reference frame; failure is decided afterwards by the scorer), initial pause 0, one thread per rollout.
# The SONIC release bundle runs on every invocation as the control row (label sonic_release). Each split writes
# <output>/<split>/trajectories/<label>/seed_0/*.npz and md_metrics_mdonly.csv, scored with
# WBT_MD_ORI_TERMINATION=0 (failure = pelvis-height error above 0.30 m only). Then:
#   python -m holosoma_tracker.eval.motiondecode.score <output dir> --check
#
# env: POLICIES   whitespace-separated <label>=<policy.yaml relative to the harness>
#      SUITES     default "md_locomotion md_manipulation md_ground md_dance"
#      WORKERS    parallel rollouts (default: the usable CPUs - 2, i.e. this process's CPU affinity set capped by the
#                 cgroup CPU quota of a container; a container without a CPU limit sees the host's CPUs, so set it to
#                 the CPUs you were given)
#      NO_CONTROL "1" skips the SONIC release control row (e.g. when re-running one policy family)
# No -e: a failing rollout or scoring step is logged and the remaining splits still run.
set -uo pipefail
HARNESS="$(cd "${1:?usage: run_md.sh <harness dir> <output dir>}" && pwd)"
OUT="$(mkdir -p "${2:?usage: run_md.sh <harness dir> <output dir>}" && cd "$2" && pwd)"
cd "${HARNESS}"
export OMP_NUM_THREADS=1 ORT_NUM_THREADS=1 SIM2REAL_ORT_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="${HARNESS}/.venv/bin/python"
if [ -z "${WORKERS:-}" ]; then
  # The CPUs this process may run on, capped by the cgroup CPU quota (cpu.max on cgroup v2, cfs quota / period on v1):
  # in a container the online CPUs are the host's.
  WORKERS="$("${PY}" - <<'PY'
import os
from pathlib import Path

cpus = len(os.sched_getaffinity(0))
v1 = [root for root in ("/sys/fs/cgroup/cpu", "/sys/fs/cgroup/cpu,cpuacct") if Path(root, "cpu.cfs_quota_us").is_file()]
if Path("/sys/fs/cgroup/cpu.max").is_file():
    quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
elif v1:
    quota, period = (Path(v1[0], name).read_text().strip() for name in ("cpu.cfs_quota_us", "cpu.cfs_period_us"))
else:
    quota, period = "max", "1"
if quota not in ("max", "-1"):
    cpus = min(cpus, max(1, int(quota) // int(period)))
print(max(1, cpus - 2))
PY
)"
fi
SUITES="${SUITES:-md_locomotion md_manipulation md_ground md_dance}"
CONTROL_YAML=checkpoints/sonic/release/g1/policy.yaml

PARGS=()
[ "${NO_CONTROL:-0}" = 1 ] || PARGS+=(--policy "sonic_release=${CONTROL_YAML}")
for p in ${POLICIES:-}; do
  test -s "${p#*=}" || { echo "[FAIL] missing policy ${p}" >&2; exit 2; }
  PARGS+=(--policy "${p}")
done
[ "${#PARGS[@]}" -gt 0 ] || { echo "[FAIL] no policies" >&2; exit 2; }
echo "[RUN] workers=${WORKERS} suites=${SUITES} ${PARGS[*]}"

# Every rollout resolves the hf:// models of its robot (the plant MJCF of --robot g1-model15), its policy and its split
# manifest. Fetch them once, then run the rollouts offline, so that hundreds of parallel rollouts do not run into the
# Hugging Face API rate limit.
"${PY}" - "${CONTROL_YAML}" ${POLICIES:-} <<'PY' || { echo "[FAIL] could not fetch the hf:// models" >&2; exit 2; }
import pathlib
import re
import sys

from huggingface_hub import snapshot_download

texts = [path.read_text(encoding="utf-8") for path in pathlib.Path("sim2real/config/robots").glob("*.py")]
texts += [path.read_text(encoding="utf-8") for path in pathlib.Path(".").glob("datasets/**/manifest.json")]
texts += [pathlib.Path(arg.split("=", 1)[-1]).read_text(encoding="utf-8") for arg in sys.argv[1:]]
refs = sorted({match.groups() for text in texts for match in re.finditer(r"hf://([^/@\s\"']+/[^/@\s\"']+)@([^/\s\"']+)/", text)})
for repo, revision in refs:
    snapshot_download(repo, revision=revision)
    print(f"    cached hf://{repo}@{revision}")
PY
export HF_HUB_OFFLINE=1

for suite in ${SUITES}; do
  root="datasets/motiondecode/${suite#md_}"
  test -s "${root}/motion-list.txt" || { echo "[FAIL] ${root} missing: run fetch.py" >&2; exit 2; }
  "${PY}" scripts/tracking_experiment/run_tracking_metrics_eval.py \
    --motions-root "${root}" --motion-list "${root}/motion-list.txt" --output-dir "${OUT}/${suite}" \
    --max-workers "${WORKERS}" --seeds 0 --initial-pause-s 0.0 --robot g1-model15 --skip-existing \
    "${PARGS[@]}" > "${OUT}/${suite}.log" 2>&1 || echo "[FAIL] ${suite} rollouts rc=$? (see ${OUT}/${suite}.log)"
  find "${OUT}/${suite}/trajectories" -name '*.npz' ! -name '*.pose_source.npz' | sort > "${OUT}/${suite}.alltrajs.txt"
  echo "[ROLLOUT] ${suite}: $(wc -l < "${OUT}/${suite}.alltrajs.txt") trajectories"
  # shellcheck disable=SC2046
  WBT_MD_ORI_TERMINATION=0 "${PY}" scripts/tracking_experiment/compute_tracking_metrics_md.py \
    $(cat "${OUT}/${suite}.alltrajs.txt") \
    --output-json "${OUT}/${suite}/md_metrics_mdonly.json" --output-csv "${OUT}/${suite}/md_metrics_mdonly.csv" \
    > "${OUT}/${suite}.md_score_mdonly.log" 2>&1 || echo "[FAIL] ${suite} scoring rc=$?"
  echo "[SCORED] ${suite}"
done

echo "[COMPLETE] score with: python -m holosoma_tracker.eval.motiondecode.score ${OUT} --check"
