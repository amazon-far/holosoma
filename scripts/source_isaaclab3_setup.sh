#!/usr/bin/env bash
if [ -n "${BASH_SOURCE[0]:-}" ]; then
    ISAACLAB3_SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd ) || return
elif [ -n "${ZSH_VERSION:-}" ]; then
    ISAACLAB3_SCRIPT_DIR=$( cd -- "$( dirname -- "${(%):-%x}" )" &> /dev/null && pwd ) || return
fi

source "$ISAACLAB3_SCRIPT_DIR/source_common.sh" || return
source "$ISAACLAB3_SCRIPT_DIR/versions.sh" || return
export ISAACLAB3_ENV_ROOT=${ISAACLAB3_ENV_ROOT:-$WORKSPACE_DIR/envs/hslab3-${ISAACLAB3_SETUP_ID}}
export ISAACLAB3_DIR=${ISAACLAB3_DIR:-$WORKSPACE_DIR/IsaacLab3-${ISAACLAB3_REF}}
source "$ISAACLAB3_ENV_ROOT/bin/activate" || return
export OMNI_KIT_ACCEPT_EULA=1

if [[ -n ${ISAACSIM_ROOT_PATH:-} ]]; then
    ISAACLAB3_ORIGINAL_PYTHONPATH=${PYTHONPATH:-}
    export ISAAC_PATH=$ISAACSIM_ROOT_PATH
    export CARB_APP_PATH=$ISAACSIM_ROOT_PATH/kit
    export EXP_PATH=$ISAACSIM_ROOT_PATH/apps
    # Native library lookup must be prepared before Python starts. Merely
    # exposing these directories does not import Kit or a physics engine.
    source "$ISAACSIM_ROOT_PATH/setup_python_env.sh" || return
    ISAACLAB3_SITE_PACKAGES=$("$ISAACLAB3_ENV_ROOT/bin/python" -c 'import site; print(site.getsitepackages()[0])') || return
    # Defer Kit's Python packages until the configured backend requires Kit.
    # Keep the locked venv ahead of Kit's older prebundled dependencies.
    export ISAACLAB3_KIT_PYTHONPATH="$ISAACLAB3_SITE_PACKAGES:${PYTHONPATH:-}"
    PYTHONPATH=$("$ISAACLAB3_ENV_ROOT/bin/python" - "$ISAACSIM_ROOT_PATH" "$ISAACLAB3_ORIGINAL_PYTHONPATH" <<'PY'
import os
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
runtime_paths = [root / path for path in ("python_packages", "kit/kernel", "kit/plugins", "exts", "extscache")]
print(os.pathsep.join(
    path for path in sys.argv[2].split(os.pathsep)
    if path and not any(Path(path).resolve().is_relative_to(prefix) for prefix in runtime_paths)
))
PY
) || return
    export PYTHONPATH
    unset ISAACLAB3_ORIGINAL_PYTHONPATH
else
    # Pip's full runtime lives outside the standalone namespace directory.
    export ISAACLAB3_KIT_PYTHONPATH="$ISAACLAB3_ENV_ROOT/isaacsim-runtime"
fi

isaaclab3_install_holosoma() {
    # Lab 3's locked NumPy replaces the core package's NumPy 1 requirement.
    uv pip install --python "$ISAACLAB3_ENV_ROOT/bin/python" \
        --overrides "$ISAACLAB3_SCRIPT_DIR/isaaclab3_constraints.txt" \
        -e "$ISAACLAB3_SCRIPT_DIR/../src/holosoma[unitree,booster]" imageio-ffmpeg
}
