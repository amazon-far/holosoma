#!/usr/bin/env bash
# Shared setup for the whole-body tracking demos. Source it with PROJECT_ROOT set: it checks the OS,
# activates the retargeting environment and changes into RETARGET_DIR.

# Detect operating system and check if it's supported
OS="$(uname -s)"
case "${OS}" in
    Linux*)
        echo "Detected Linux OS - proceeding..."
        ;;
    Darwin*)
        echo "Error: Mac OS is not supported. This script requires Ubuntu/Linux for IsaacSim."
        exit 1
        ;;
    CYGWIN*|MINGW*)
        echo "Error: Windows is not supported. This script requires Ubuntu/Linux for IsaacSim."
        exit 1
        ;;
    *)
        echo "Error: Unsupported operating system: ${OS}. This script requires Ubuntu/Linux for IsaacSim."
        exit 1
        ;;
esac

# Source retargeting setup script (for retargeting and data conversion)
echo "Sourcing retargeting setup..."
source "$PROJECT_ROOT/scripts/source_retargeting_setup.sh"

# Ensure holosoma_retargeting is installed with correct dependencies (e.g. numpy version)
pip install -e "$PROJECT_ROOT/src/holosoma_retargeting" --quiet

# Change to retargeting directory
RETARGET_DIR="$PROJECT_ROOT/src/holosoma_retargeting/holosoma_retargeting"
cd "$RETARGET_DIR"

# Switch to the IsaacSim environment for whole-body tracking training.
source_isaacsim_env() {
    echo "Sourcing IsaacSim setup..."
    cd "$PROJECT_ROOT"
    unset CONDA_ENV_NAME
    source "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh"

    # Ensure holosoma and isaaclab are installed in the IsaacSim env
    HOLOSOMA_DEPS_DIR="${HOLOSOMA_DEPS_DIR:-$HOME/.holosoma_deps}"
    pip install -e "$PROJECT_ROOT/src/holosoma[unitree,booster]" --quiet
    if ! python -c "import isaaclab" 2>/dev/null; then
        echo "isaaclab not found, reinstalling..."
        pip install 'setuptools<81' --quiet
        echo 'setuptools<81' > /tmp/hs-build-constraints.txt
        PIP_BUILD_CONSTRAINT=/tmp/hs-build-constraints.txt CMAKE_POLICY_VERSION_MINIMUM=3.5 \
            pip install -e "$HOLOSOMA_DEPS_DIR/IsaacLab/source/isaaclab" --quiet
        rm /tmp/hs-build-constraints.txt
    fi
}
