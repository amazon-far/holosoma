#!/usr/bin/env bash
# Exit on error, and print commands
set -e

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
ROOT_DIR=$(dirname "$SCRIPT_DIR")
source "${SCRIPT_DIR}/versions.sh"

if ! command -v sudo &> /dev/null; then
  # in docker build sudo isn't available, but it's ok
  echo "Warning: sudo could not be found, you may need to run this script with sudo"
  function sudo { "$@"; }
  export -f sudo
fi

# Parse command-line arguments
INSTALL_WARP=true  # Default: install warp (GPU-accelerated)
# Skip the runtime NVIDIA driver check before the Warp install. The check needs
# nvidia-smi, which is unavailable inside `docker build` (no GPU at build time);
# the GPU is required at run time, not install time. Settable via env for the
# Dockerfile build-arg path.
SKIP_DRIVER_CHECK=${SKIP_DRIVER_CHECK:-false}

while [[ $# -gt 0 ]]; do
  case $1 in
    --no-warp)
      INSTALL_WARP=false
      echo "MuJoCo Warp (GPU) installation disabled - CPU-only mode"
      shift
      ;;
    --skip-driver-check)
      SKIP_DRIVER_CHECK=true
      shift
      ;;
    --help|-h)
      echo "Usage: $0 [--no-warp] [--skip-driver-check]"
      echo ""
      echo "Options:"
      echo "  --no-warp            Skip MuJoCo Warp installation (CPU-only)"
      echo "  --skip-driver-check  Skip the NVIDIA driver check (for GPU-less"
      echo "                       build environments; GPU still required at run time)"
      echo "  --help, -h           Show this help message"
      echo ""
      echo "Default: GPU-accelerated installation (WarpBackend + ClassicBackend)"
      echo ""
      echo "Examples:"
      echo "  # Initial setup (default: with GPU acceleration)"
      echo "  $0"
      echo ""
      echo "  # Setup without GPU acceleration (CPU-only)"
      echo "  $0 --no-warp"
      echo ""
      echo "Note: GPU acceleration requires NVIDIA driver >= 555.58.02"
      exit 0
      ;;
    *)
      echo "Unknown option: $1"
      echo "Usage: $0 [--no-warp]"
      echo "Use --help for more information"
      exit 1
      ;;
  esac
done

# Create overall workspace

# Use CONDA_ENV_NAME if provided, otherwise default to "hsmujoco"
CONDA_ENV_NAME=${CONDA_ENV_NAME:-hsmujoco}
echo "conda environment name is set to: $CONDA_ENV_NAME"

source ${SCRIPT_DIR}/source_common.sh
ENV_ROOT=$CONDA_ROOT/envs/$CONDA_ENV_NAME
SENTINEL_FILE=${WORKSPACE_DIR}/.env_setup_finished_${CONDA_ENV_NAME}_mujoco-${MUJOCO_VERSION}
WARP_SENTINEL_FILE=${WORKSPACE_DIR}/.env_setup_finished_${CONDA_ENV_NAME}_mujoco-warp-${MUJOCO_WARP_COMMIT}_warp-${WARP_LANG_VERSION}

mkdir -p $WORKSPACE_DIR

if [[ -x $ENV_ROOT/bin/python ]]; then
  ACTUAL_PYTHON_VERSION=$("$ENV_ROOT/bin/python" -c \
    'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
  if [[ $ACTUAL_PYTHON_VERSION != "3.11" ]]; then
    echo "$CONDA_ENV_NAME requires Python 3.11; the existing environment uses $ACTUAL_PYTHON_VERSION."
    echo "Remove $ENV_ROOT and rerun this script."
    exit 1
  fi
fi

if [[ ! -f $SENTINEL_FILE ]]; then
  # Detect OS and architecture
  OS_NAME="$(uname -s)"
  ARCH_NAME="$(uname -m)"

  # Install miniconda (reuse existing logic)
  if [[ ! -d $CONDA_ROOT ]]; then
    mkdir -p $CONDA_ROOT

    # Decide installer name based on OS/arch
    if [[ "$OS_NAME" == "Linux" ]]; then
      MINICONDA_INSTALLER="Miniconda3-latest-Linux-x86_64.sh"
    elif [[ "$OS_NAME" == "Darwin" ]]; then
      if [[ "$ARCH_NAME" == "arm64" ]]; then
        # Apple Silicon
        MINICONDA_INSTALLER="Miniconda3-latest-MacOSX-arm64.sh"
      else
        # Intel Mac
        MINICONDA_INSTALLER="Miniconda3-latest-MacOSX-x86_64.sh"
      fi
    else
      echo "Unsupported OS: $OS_NAME"
      exit 1
    fi

    curl "https://repo.anaconda.com/miniconda/${MINICONDA_INSTALLER}" -o "$CONDA_ROOT/miniconda.sh"
    bash $CONDA_ROOT/miniconda.sh -b -u -p $CONDA_ROOT
    rm $CONDA_ROOT/miniconda.sh
  fi

  # Create the conda environment
  if [[ ! -d $ENV_ROOT ]]; then
    $CONDA_ROOT/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
    $CONDA_ROOT/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
    # Solve with libmamba, conda's own default solver, instead of installing mamba into base:
    # that install pulls conda-forge's conda into base and breaks the bundled ToS plugin.
    $CONDA_ROOT/bin/conda create -y --solver libmamba -n $CONDA_ENV_NAME python=3.11 -c conda-forge --override-channels
  fi

  source $CONDA_ROOT/bin/activate $CONDA_ENV_NAME

  # Install system dependencies for MuJoCo
  # Note: These may require sudo access - document this requirement
  echo "Installing system dependencies for MuJoCo..."
  # sudo apt-get update
  # sudo apt-get install -y libgl1-mesa-dev libxinerama-dev libxcursor-dev libxrandr-dev libxi-dev

  # Install libstdcxx-ng to fix potential GLIBCXX issues (Linux only)
  if [[ "$OS_NAME" == "Linux" ]]; then
    conda install -c conda-forge -y libstdcxx-ng
  fi

  # Install ffmpeg for video encoding (consistent with other envs)
  conda install -c conda-forge -y ffmpeg

  # Install MuJoCo and related packages
  echo "Installing MuJoCo Python bindings..."
  pip install --upgrade pip

  # Core MuJoCo packages
  pip install "mujoco==${MUJOCO_VERSION}"
  pip install mujoco-python-viewer
  # Optional: Gymnasium MuJoCo environments (if needed for compatibility)
 # pip install "gymnasium[mujoco]"

  # Scientific computing stack (ensure compatibility)
  #pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  #pip install numpy scipy matplotlib

  # Install Holosoma packages
  echo "Installing Holosoma packages"
  pip install -U pip
  if [[ "$OS_NAME" == "Linux" ]]; then
    pip install -e "$ROOT_DIR/src/holosoma[unitree, booster]"
  elif [[ "$OS_NAME" == "Darwin" ]]; then
    echo "Warning: only unitree support for osx"
    pip install -e "$ROOT_DIR/src/holosoma[unitree]"
  else
    echo "Unsupported OS: $OS_NAME"
    exit 1
  fi

  # Validate MuJoCo installation
  echo "Validating MuJoCo installation..."
  python -c "import mujoco; print(f'MuJoCo version: {mujoco.__version__}')"
  python -c "import mujoco_viewer; print('MuJoCo viewer imported successfully')"

  # Create validation script for later testing
  cat > $WORKSPACE_DIR/validate_mujoco.py << 'EOF'
#!/usr/bin/env python3
"""Validation script for MuJoCo installation."""

import sys
import mujoco
import numpy as np

def validate_mujoco():
    """Validate MuJoCo installation with basic functionality test."""
    print(f"MuJoCo version: {mujoco.__version__}")

    # Test basic model creation
    xml_string = """
    <mujoco>
      <worldbody>
        <body name="box" pos="0 0 1">
          <geom type="box" size="0.1 0.1 0.1"/>
          <joint type="free"/>
        </body>
      </worldbody>
    </mujoco>
    """

    try:
        model = mujoco.MjModel.from_xml_string(xml_string)
        data = mujoco.MjData(model)

        # Test simulation step
        mujoco.mj_step(model, data)

        print("✓ Basic MuJoCo functionality validated")
        print(f"✓ Model has {model.nbody} bodies, {model.nq} DOFs")
        return True

    except Exception as e:
        print(f"✗ MuJoCo validation failed: {e}")
        return False

if __name__ == "__main__":
    success = validate_mujoco()
    sys.exit(0 if success else 1)
EOF

  # Run validation
  python $WORKSPACE_DIR/validate_mujoco.py

  bash "$ROOT_DIR/scripts/setup_tracker.sh"
  touch $SENTINEL_FILE
  echo ""
  echo "=========================================="
  echo "Base MuJoCo environment setup completed!"
  echo "=========================================="
  echo ""
  echo "✓ MuJoCo CPU backend (ClassicBackend) installed"
  echo ""
  echo "Activate with: source scripts/source_mujoco_setup.sh"
  echo "=========================================="
fi

# Separate Warp installation (can be run independently after base install)
if [[ "$INSTALL_WARP" == "true" ]] && [[ ! -f $WARP_SENTINEL_FILE ]]; then
  echo ""
  echo "Installing MuJoCo Warp (GPU acceleration)..."

  # Ensure conda environment is activated
  source $CONDA_ROOT/bin/activate $CONDA_ENV_NAME

  # Check NVIDIA driver version (required for CUDA 12.4+)
  MIN_DRIVER_VERSION="555.58.02"
  DRIVER_VERSION=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1)

  # Check if driver exists and meets minimum version
  if [[ "$SKIP_DRIVER_CHECK" == "true" ]]; then
    echo "Skipping NVIDIA driver check (--skip-driver-check); GPU required at run time"
  elif [ -z "$DRIVER_VERSION" ] || [[ "$DRIVER_VERSION" < "$MIN_DRIVER_VERSION" ]]; then
    echo ""
    echo "❌ ERROR: NVIDIA driver not found or too old!"
    echo ""
    if [ -z "$DRIVER_VERSION" ]; then
      echo "Status: No NVIDIA driver detected"
    else
      echo "Current driver:  $DRIVER_VERSION"
    fi
    echo "Minimum required: $MIN_DRIVER_VERSION (for CUDA 12.4+ support)"
    echo ""
    echo "MuJoCo Warp requires:"
    echo "  - NVIDIA GPU (CUDA-capable)"
    echo "  - NVIDIA driver >= $MIN_DRIVER_VERSION (for CUDA 12.4+)"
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

  if [[ -n "$DRIVER_VERSION" ]]; then
    echo "✓ NVIDIA driver version: $DRIVER_VERSION (meets minimum $MIN_DRIVER_VERSION)"
  fi

  if [[ ! -d $WORKSPACE_DIR/mujoco_warp ]]; then
    git clone https://github.com/google-deepmind/mujoco_warp.git "$WORKSPACE_DIR/mujoco_warp"
  fi
  if [[ $(git -C "$WORKSPACE_DIR/mujoco_warp" rev-parse HEAD) != "$MUJOCO_WARP_COMMIT" ]]; then
    git -C "$WORKSPACE_DIR/mujoco_warp" fetch origin "$MUJOCO_WARP_COMMIT"
    git -C "$WORKSPACE_DIR/mujoco_warp" checkout "$MUJOCO_WARP_COMMIT"
  fi
  pip install uv
  # uv resolves only the packages named in this operation and otherwise may
  # upgrade NumPy past Holosoma's <2 requirement through the JAX CUDA extra.
  # The dev viewer pulls a conflicting mujoco-core into MuJoCo's package namespace.
  uv pip install -e "$WORKSPACE_DIR/mujoco_warp[cuda]" \
    "mujoco==$MUJOCO_VERSION" "warp-lang==$WARP_LANG_VERSION" "numpy>=1.23.5,<2"

  touch $WARP_SENTINEL_FILE

  echo ""
  echo "=========================================="
  echo "MuJoCo Warp installation completed!"
  echo "=========================================="
  echo ""
  echo "✓ GPU acceleration enabled (WarpBackend)"
  echo "✓ Both backends now available: ClassicBackend (CPU) + WarpBackend (GPU)"
  echo ""
  echo "Activate with: source scripts/source_mujoco_setup.sh"
  echo "=========================================="
fi

echo ""
if [[ -f $WARP_SENTINEL_FILE ]]; then
  echo "MuJoCo environment ready with GPU acceleration (ClassicBackend + WarpBackend)"
elif [[ "$INSTALL_WARP" == "false" ]] && [[ -f $SENTINEL_FILE ]]; then
  echo "MuJoCo environment ready (CPU-only ClassicBackend)"
  echo ""
  echo "To add GPU acceleration later, run:"
  echo "  bash scripts/setup_mujoco.sh"
else
  echo "MuJoCo environment ready."
fi
echo "Use 'source scripts/source_mujoco_setup.sh' to activate."
