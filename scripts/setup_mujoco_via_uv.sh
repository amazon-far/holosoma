#!/bin/bash
# Exit on error, and print commands
set -e

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
ROOT_DIR=$(dirname "$SCRIPT_DIR")
source "${SCRIPT_DIR}/versions.sh"

# Parse command-line arguments
INSTALL_WARP=true
INSTALL_ROBOT_SDKS=true
PYTHON_VERSION=""
REINSTALL=false
LEGACY=false

while [[ $# -gt 0 ]]; do
  case $1 in
    --legacy)
      LEGACY=true
      shift
      ;;
    --no-warp)
      INSTALL_WARP=false
      echo "MuJoCo Warp (GPU) installation disabled - CPU-only mode"
      shift
      ;;
    --no-robot-sdks)
      INSTALL_ROBOT_SDKS=false
      echo "Robot SDK installation disabled (unitree, booster)"
      shift
      ;;
    --python)
      PYTHON_VERSION="$2"
      shift 2
      ;;
    --reinstall)
      REINSTALL=true
      echo "Reinstall requested — existing environment will be removed"
      shift
      ;;
    --help|-h)
      echo "Usage: $0 [--legacy] [--no-warp] [--no-robot-sdks] [--python VERSION] [--reinstall]"
      echo ""
      echo "Options:"
      echo "  --legacy           Install MuJoCo $MUJOCO_LEGACY_VERSION and Warp $MUJOCO_LEGACY_WARP_LANG_VERSION in .venv/hsmujoco_legacy"
      echo "  --no-warp          Skip MuJoCo Warp installation (CPU-only)"
      echo "  --no-robot-sdks    Skip robot SDK installation (unitree, booster)"
      echo "  --python VERSION   Python version (current: >=3.11, legacy: >=3.10)"
      echo "  --reinstall        Remove existing environment and reinstall from scratch"
      echo "  --help, -h         Show this help message"
      echo ""
      echo "Default: GPU-accelerated installation with robot SDKs"
      echo ""
      echo "Python auto-detection (when --python is not specified):"
      echo "  Ubuntu 22.04 → Python 3.11 (standalone, without ROS2 Humble)"
      echo "                Legacy uses Python 3.10 for ROS2 Humble"
      echo "  Ubuntu 24.04 → Python 3.12 (ROS2 Jazzy compatible)"
      echo "  Other         → Python 3.11"
      echo ""
      echo "Note: ROS2 is optional. The environment works standalone."
      echo "      Use 'source scripts/source_mujoco_uv_setup.sh' to activate"
      echo "      (it will source ROS2 automatically if installed)."
      echo ""
      echo "Examples:"
      echo "  # Full setup (default: with GPU acceleration + robot SDKs)"
      echo "  $0"
      echo ""
      echo "  # Setup without GPU acceleration (CPU-only)"
      echo "  $0 --no-warp"
      echo ""
      echo "  # Setup with specific Python version, no robot SDKs"
      echo "  $0 --python 3.11 --no-robot-sdks"
      echo ""
      echo "  # Force clean reinstall with a different Python version"
      echo "  $0 --reinstall --python 3.12 --no-warp"
      echo ""
      echo "  # Previous dependency versions in a separate environment"
      echo "  $0 --legacy"
      echo "  source scripts/source_mujoco_uv_setup.sh --legacy"
      echo ""
      echo "Note: GPU acceleration requires NVIDIA driver >= $MIN_DRIVER_VERSION"
      echo "      Legacy requires NVIDIA driver >= $MUJOCO_LEGACY_MIN_DRIVER_VERSION"
      exit 0
      ;;
    *)
      echo "Unknown option: $1"
      echo "Usage: $0 [--legacy] [--no-warp] [--no-robot-sdks] [--python VERSION] [--reinstall]"
      echo "Use --help for more information"
      exit 1
      ;;
  esac
done

ENV_NAME=hsmujoco
MIN_PYTHON_VERSION=3.11
MUJOCO_WARP_SPEC="mujoco-warp[cuda]==${MUJOCO_WARP_VERSION}"
MUJOCO_WARP_SETUP_ID=$MUJOCO_WARP_VERSION
PROFILE_ARGS=""
GPU_REQUIREMENT="NVIDIA GPU (Turing or newer)"
if [[ "$LEGACY" == "true" ]]; then
  ENV_NAME=hsmujoco_legacy
  MUJOCO_VERSION=$MUJOCO_LEGACY_VERSION
  WARP_LANG_VERSION=$MUJOCO_LEGACY_WARP_LANG_VERSION
  MIN_DRIVER_VERSION=$MUJOCO_LEGACY_MIN_DRIVER_VERSION
  MIN_PYTHON_VERSION=3.10
  MUJOCO_WARP_SPEC="mujoco-warp[cuda] @ git+https://github.com/google-deepmind/mujoco_warp.git@${MUJOCO_LEGACY_WARP_COMMIT}"
  MUJOCO_WARP_SETUP_ID=$MUJOCO_LEGACY_WARP_COMMIT
  PROFILE_ARGS=" --legacy"
  GPU_REQUIREMENT="NVIDIA GPU supported by Warp $WARP_LANG_VERSION"
fi
VENV_DIR=$ROOT_DIR/.venv/$ENV_NAME

# Sentinel files
SENTINEL_FILE=${VENV_DIR}/.env_uv_setup_finished_${ENV_NAME}_mujoco-${MUJOCO_VERSION}
WARP_SENTINEL_FILE=${VENV_DIR}/.env_uv_setup_finished_${ENV_NAME}_mujoco-warp-${MUJOCO_WARP_SETUP_ID}_warp-${WARP_LANG_VERSION}

# Reinstall: remove existing venv and sentinels so all install blocks run fresh
if [[ "$REINSTALL" == "true" ]] && [[ -d "$VENV_DIR" ]]; then
  echo "Removing existing environment at $VENV_DIR..."
  rm -rf "$VENV_DIR"
fi

# Install uv if not present
if ! command -v uv &> /dev/null; then
  echo "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  # Source the env so uv is available in this session
  source $HOME/.local/bin/env 2>/dev/null || export PATH="$HOME/.local/bin:$PATH"
fi

echo "uv version: $(uv --version)"

# Ubuntu 24.04 uses Python 3.12 for ROS2 Jazzy. On Ubuntu 22.04, the legacy
# profile uses Python 3.10 for ROS2 Humble; the current profile needs 3.11.
if [[ -z "$PYTHON_VERSION" ]]; then
  PYTHON_VERSION="3.11"
  OS_NAME_DETECT="$(uname -s)"
  if [[ "$OS_NAME_DETECT" == "Linux" && -f /etc/os-release ]]; then
    UBUNTU_VERSION=$(grep '^VERSION_ID=' /etc/os-release | cut -d'"' -f2)
    case "$UBUNTU_VERSION" in
      22.04)
        PYTHON_VERSION=$MIN_PYTHON_VERSION
        echo "Detected Ubuntu 22.04 → using Python $PYTHON_VERSION"
        ;;
      24.04)
        PYTHON_VERSION="3.12"
        echo "Detected Ubuntu 24.04 → using Python 3.12 (ROS2 Jazzy compatible)"
        ;;
      *)
        echo "Ubuntu $UBUNTU_VERSION detected — using Python 3.11"
        ;;
    esac
  fi
fi

# Base installation
if [[ ! -f $SENTINEL_FILE ]]; then
  OS_NAME="$(uname -s)"

  # Create venv
  echo "Creating virtual environment at $VENV_DIR..."
  UV_PYTHON_FLAG=""
  if [[ -n "$PYTHON_VERSION" ]]; then
    UV_PYTHON_FLAG="--python $PYTHON_VERSION"
  fi
  uv venv $UV_PYTHON_FLAG "$VENV_DIR"

  # Activate venv
  source "$VENV_DIR/bin/activate"

  if ! python -c "import sys; sys.exit(sys.version_info[:2] < tuple(map(int, '$MIN_PYTHON_VERSION'.split('.'))))"; then
    echo "MuJoCo $MUJOCO_VERSION requires Python $MIN_PYTHON_VERSION or later."
    echo "Rerun with --reinstall$PROFILE_ARGS --python $MIN_PYTHON_VERSION."
    exit 1
  fi

  # Install MuJoCo and related packages
  echo "Installing MuJoCo Python bindings..."
  uv pip install "mujoco==${MUJOCO_VERSION}" mujoco-python-viewer

  # Install Holosoma packages
  echo "Installing Holosoma packages..."
  HOLOSOMA_PACKAGE="$ROOT_DIR/src/holosoma"
  if [[ "$INSTALL_ROBOT_SDKS" == "true" && "$OS_NAME" == "Linux" ]]; then
    HOLOSOMA_PACKAGE="$HOLOSOMA_PACKAGE[unitree,booster]"
  else
    if [[ "$INSTALL_ROBOT_SDKS" == "true" && "$OS_NAME" == "Darwin" ]]; then
      echo "Note: Robot SDK wheels (unitree, booster) are not available for macOS."
      echo "Installing holosoma without robot SDK extras."
    fi
  fi

  # Keep the selected versions even in CPU-only environments. NumPy 2 breaks
  # binary compatibility with system packages such as pinocchio and ROS2 Humble.
  uv pip install -e "$HOLOSOMA_PACKAGE" "mujoco==${MUJOCO_VERSION}" \
    "warp-lang==${WARP_LANG_VERSION}" 'numpy>=1.23.5,<2'

  # Validate MuJoCo installation
  echo "Validating MuJoCo installation..."
  python -c "import mujoco; print(f'MuJoCo version: {mujoco.__version__}')"
  python -c "import mujoco_viewer; print('MuJoCo viewer imported successfully')"

  touch $SENTINEL_FILE
  echo ""
  echo "=========================================="
  echo "Base MuJoCo environment setup completed!"
  echo "=========================================="
  echo ""
  echo "  MuJoCo CPU backend (ClassicBackend) installed"
  echo ""
  echo "Activate with: source scripts/source_mujoco_uv_setup.sh$PROFILE_ARGS"
  echo "=========================================="
fi

# Separate Warp installation (can be run independently after base install)
if [[ "$INSTALL_WARP" == "true" ]] && [[ ! -f $WARP_SENTINEL_FILE ]]; then
  echo ""
  echo "Installing MuJoCo Warp (GPU acceleration)..."

  # Ensure venv is activated
  source "$VENV_DIR/bin/activate"

  # Check the driver before installing the selected Warp version.
  DRIVER_VERSION=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1 || true)

  if [ -z "$DRIVER_VERSION" ] || ! printf '%s\n' "$MIN_DRIVER_VERSION" "$DRIVER_VERSION" | sort -V -C; then
    echo ""
    echo "ERROR: NVIDIA driver not found or too old!"
    echo ""
    if [ -z "$DRIVER_VERSION" ]; then
      echo "Status: No NVIDIA driver detected"
    else
      echo "Current driver:  $DRIVER_VERSION"
    fi
    echo "Minimum required: $MIN_DRIVER_VERSION (for Warp $WARP_LANG_VERSION)"
    echo ""
    echo "MuJoCo Warp requires:"
    echo "  - $GPU_REQUIREMENT"
    echo "  - NVIDIA driver >= $MIN_DRIVER_VERSION"
    echo ""
    echo "Install/Upgrade NVIDIA driver:"
    echo "  1. Check available drivers: ubuntu-drivers devices"
    echo "  2. Install recommended:    sudo ubuntu-drivers install"
    echo "  3. Or install specific:    sudo ubuntu-drivers install nvidia:590"
    echo "  4. Reboot:                 sudo reboot"
    echo ""
    echo "Reference: https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/"
    echo ""
    echo "After driver installation, re-run this script"
    echo "(or use --no-warp for CPU-only installation)"
    exit 1
  fi

  echo "NVIDIA driver version: $DRIVER_VERSION (meets minimum $MIN_DRIVER_VERSION)"

  # Co-resolve with the numpy pin: on its own, mujoco-warp[cuda] pulls the newest jax, which
  # requires numpy>=2 and silently upgrades past the pin the base install set.
  uv pip install \
    "$MUJOCO_WARP_SPEC" \
    "mujoco==${MUJOCO_VERSION}" "warp-lang==${WARP_LANG_VERSION}" 'numpy>=1.23.5,<2'

  touch $WARP_SENTINEL_FILE

  echo ""
  echo "=========================================="
  echo "MuJoCo Warp installation completed!"
  echo "=========================================="
  echo ""
  echo "  GPU acceleration enabled (WarpBackend)"
  echo "  Both backends now available: ClassicBackend (CPU) + WarpBackend (GPU)"
  echo ""
  echo "Activate with: source scripts/source_mujoco_uv_setup.sh$PROFILE_ARGS"
  echo "=========================================="
fi

echo ""
if [[ -f $WARP_SENTINEL_FILE ]]; then
  echo "MuJoCo environment ready with GPU acceleration (ClassicBackend + WarpBackend)"
elif [[ "$INSTALL_WARP" == "false" ]] && [[ -f $SENTINEL_FILE ]]; then
  echo "MuJoCo environment ready (CPU-only ClassicBackend)"
  echo ""
  echo "To add GPU acceleration later, run:"
  echo "  bash scripts/setup_mujoco_via_uv.sh$PROFILE_ARGS"
else
  echo "MuJoCo environment ready."
fi
echo "Use 'source scripts/source_mujoco_uv_setup.sh$PROFILE_ARGS' to activate."
