#!/bin/bash
# Activation script for the uv-based MuJoCo environment
# Usage: source scripts/source_mujoco_uv_setup.sh [--legacy]

# Detect script directory (works in both bash and zsh)
if [ -n "${BASH_SOURCE[0]}" ]; then
    SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
elif [ -n "${ZSH_VERSION}" ]; then
    SCRIPT_DIR=$( cd -- "$( dirname -- "${(%):-%x}" )" &> /dev/null && pwd )
fi

ROOT_DIR=$(dirname "$SCRIPT_DIR")
ENV_NAME=hsmujoco
PROFILE_ARGS=""
if [[ "${1:-}" == "--legacy" ]]; then
    ENV_NAME=hsmujoco_legacy
    PROFILE_ARGS=" --legacy"
fi
VENV_DIR=$ROOT_DIR/.venv/$ENV_NAME

if [[ ! -d "$VENV_DIR" ]]; then
    echo "Error: uv MuJoCo environment not found at $VENV_DIR"
    echo "Run 'bash scripts/setup_mujoco_via_uv.sh$PROFILE_ARGS' first."
    return 1 2>/dev/null || exit 1
fi

# Source ROS2 if available (before venv activation so venv packages take priority)
if [[ -f /opt/ros/jazzy/setup.bash ]]; then
    source /opt/ros/jazzy/setup.bash
    _ROS_DISTRO="jazzy"
elif [[ -f /opt/ros/humble/setup.bash ]]; then
    source /opt/ros/humble/setup.bash
    _ROS_DISTRO="humble"
fi

source "$VENV_DIR/bin/activate"

# Ensure venv bin dir is first in PATH (version managers like mise can override it)
case ":$PATH:" in
    *":$VENV_DIR/bin:"*) ;;
    *) export PATH="$VENV_DIR/bin:$PATH" ;;
esac

# Validate environment
if python -c "import mujoco" 2>/dev/null; then
    echo "MuJoCo uv environment activated successfully"
    echo "MuJoCo version: $(python -c 'import mujoco; print(mujoco.__version__)')"

    if python -c "import torch" 2>/dev/null; then
        echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
    fi

    if python -c "import mujoco_warp" 2>/dev/null; then
        echo "MuJoCo Warp version: $(python -c 'from importlib.metadata import version; print(version("mujoco-warp"))')"
    fi
    if [[ -n "${_ROS_DISTRO:-}" ]]; then
        if python -c "import rclpy" 2>/dev/null; then
            echo "ROS2 ${_ROS_DISTRO}: rclpy available"
        else
            echo "ROS2 ${_ROS_DISTRO}: sourced but rclpy not compatible (Python version mismatch?)"
        fi
    fi
else
    echo "Warning: MuJoCo environment activation may have issues"
    echo "Try running 'bash scripts/setup_mujoco_via_uv.sh$PROFILE_ARGS' to reinstall"
fi
unset _ROS_DISTRO
