#!/usr/bin/env bash
# Generic Relax TVM build script for the supported C7x boards.
# Builds (in order): DSP runtime library (c7x_host + c7x), C7x firmware + ARM
# client, vendored patches + TVM core (only when a wheel is requested), TVM x86
# wheel, and the board runtime package: the arm64 wheel, or for beagley-ai the
# tvm-ti-c7x-inference .deb.
# Select individual steps with the flags below; with no step flag, all run.
#
# Usage: build_tvm.sh --board <j722s|beagley-ai|am62d> [OPTIONS]
#
# Options:
#   --board <name>       Target board (required): j722s, beagley-ai, am62d
#   --tidl <ON|OFF>      TIDL offload (default: ON; OFF for beagley-ai)
#   --mmalib <ON|OFF>    Link MMALIB kernels directly into the firmware (default: OFF;
#                        ON for beagley-ai; always ON when --tidl ON). Use
#                        --tidl OFF --mmalib ON for an MMALIB-only build.
#   --tidl-kernels <ON|OFF>  Link TIDL's standalone C7x kernels (default: follows --tidl;
#                        always ON when --tidl ON)
#   --ddr <4gb|8gb>      Shared-DMA DDR size (not applicable to am62d)
#   --dsp-runtime        Build DSP runtime library (c7x_host + c7x)
#   --firmware           Build C7x firmware + ARM client (implies --dsp-runtime)
#   --x86                Build TVM core + x86 wheel (model compilation host)
#   --aarch64            Build the board runtime package (on-device inference):
#                        TVM core + the arm64 wheel, or for beagley-ai the .deb
#                        (needs --firmware's output; no TVM core)
#   --all                Shorthand for --dsp-runtime --firmware --x86 --aarch64
#   --setup-venv [name]  Create the uv Python venv (VENV_BUILD, else ./.venv) and
#                        install the build + test dependencies; runs first.
#                        Optional name = prompt shown on activation, "(name)"
#                        (default name: tvm-build)
#   --setup-pyenv [name] Same, but as a pyenv-virtualenv (Python 3.12) under
#                        ~/.pyenv/versions/<name> (default name: tvm-build);
#                        needs pyenv + the pyenv-virtualenv plugin
#   --clean              Remove the build directories of the selected steps
#                        (for this board) before building; never touches the venv
#   --evm-host <host>    EVM SSH target (bare hostname or IP, no user@). When
#                        set, --firmware deploys the firmware + ARM client
#                        (except on beagley-ai, whose .deb installs them) and
#                        --aarch64 copies the wheel or .deb to the EVM.
#   --help               Show this help and exit
#
# When no step flag is given, behaviour falls back to the BUILD_* env vars
# (BUILD_DSP_RUNTIME, BUILD_FIRMWARE, BUILD_X86_TVM, BUILD_AARCH64_TVM; each
# defaults to 0). Explicit flags always override the env vars.
#
# ==============================================================================
# Prerequisites
# ==============================================================================
# Run once on a fresh machine (Ubuntu 22.04 / 24.04):
#   sudo apt-get install -y build-essential cmake ninja-build pkg-config \
#       python3-dev
#   python3 -m pip install --upgrade pip setuptools build
# The wheel steps run `python -m build`; activate a venv that has `build`
# installed (or point VENV_BUILD at one).
#
# TI toolchains and SDKs: installed under /opt/ti by default (see below). The
# board's MCU+/FreeRTOS SDK, MMALIB and (for --tidl ON) c7x-mma-tidl must
# already be installed, and c7x-mma-tidl must already be built.
#
# ==============================================================================
# Environment
# ==============================================================================
# Every path below has a default for a standard /opt/ti install and can be
# overridden by exporting the variable before invoking this script -- no
# softlinks and no edits to this script needed. <board> is the --board value;
# the per-board SDK directory names follow cmake/boards.cmake.
#   TI_CGT_C7000_PATH  C7000 compiler        (/opt/ti/c7x/ti-cgt-c7000_6.2.0.LTS)
#   TI_SYSCONFIG_ROOT  SysConfig root        (/opt/ti/sysconfig)
#   PSDK_INSTALL_PATH  Per-board SDK root holding ivision/ and c7x-mma-tidl/;
#                      read by the firmware CMake build   (/opt/ti/<board>)
#   MCU_PLUS_SDK_PATH  MCU+/FreeRTOS SDK     (/opt/ti/<board>/<per-board SDK dir>)
#   MMALIB_PATH        MMALIB                (/opt/ti/<board>/<per-board mmalib dir>)
#   C7X_MMA_TIDL_PATH  c7x-mma-tidl root     (/opt/ti/<board>/c7x-mma-tidl)
#   IVISION_PATH       ivision headers       (/opt/ti/<board>/ivision)
#   ARM64_GCC_PATH     aarch64 cross-toolchain root; its bin/ is prepended to
#                      PATH. Set it empty to use a toolchain already on PATH
#                      (then set CROSS_COMPILE to its prefix too).
#                      (/opt/ti/arm/gcc-aarch64-none-elf/arm-gnu-toolchain-13.2.Rel1-x86_64-aarch64-none-elf)
#   CROSS_COMPILE      Cross-compiler prefix (aarch64-none-linux-gnu-)
#   VENV_BUILD         Python venv (with `build` installed) for the wheel steps
#                      (default: the currently active environment)
#   LLVM_DIR           LLVM CMake config dir used for the TVM core build
#                      (default: /usr/lib/llvm-15/cmake if present, else cmake's own search)
#   EVM_HOST           Same as --evm-host
#   TI_TVM_VERSION     Wheel version before the +<board> label (default: 0.27.0);
#                      e.g. TI_TVM_VERSION=1.2.0 gives ti_tvm-1.2.0+<board>
#
# Note: this script sets MCU_PLUS_SDK_PATH (<psdk>/mcu_plus_sdk), MMALIB_PATH
# (<psdk>/mmalib_11_02_00_06) and C7X_MMA_TIDL_PATH from the defaults below
# when they are not exported, for every board; export them to use other
# versions. The firmware build derives IVISION_PATH (<psdk>/ivision) from
# PSDK_INSTALL_PATH.
#
# Example (AM62D):
#   export PSDK_INSTALL_PATH=$HOME/ti/am62d
#   export MCU_PLUS_SDK_PATH=$HOME/ti/am62d/mcu_plus_sdk_am62dx_12_02_00_00
#   ./build_tvm.sh --board am62d --tidl ON
#   ./build_tvm.sh --board am62d --firmware --evm-host 192.168.1.100

set -euo pipefail

# ==============================================================================
# Local paths: set these for your machine (or export them before running)
# ==============================================================================
# TI SDK and toolchain installations. The /opt/ti/... values are defaults for a
# standard install; every one can be overridden from the environment.
TI_CGT_C7000_PATH="${TI_CGT_C7000_PATH:-/opt/ti/c7x/ti-cgt-c7000_6.2.1.LTS}"
TI_SYSCONFIG_ROOT="${TI_SYSCONFIG_ROOT:-/opt/ti/sysconfig-1.28}"
PSDK_INSTALL_PATH="${PSDK_INSTALL_PATH:-/opt/ti/am67a/ti-processor-sdk-rtos-j722s-evm-11_00_00_06}"
MCU_PLUS_SDK_PATH="${MCU_PLUS_SDK_PATH:-${PSDK_INSTALL_PATH}/mcu_plus_sdk}"
MMALIB_PATH="${MMALIB_PATH:-${PSDK_INSTALL_PATH}/mmalib_11_02_00_06}"
C7X_MMA_TIDL_PATH="${C7X_MMA_TIDL_PATH:-/home/sdomcbuild/workspace/relax-c7x-build-validate/c7x-mma-tidl}"

# Version of the wheels (ti_tvm-<version>+<board>), passed to build_wheel.sh.
TI_TVM_VERSION="${TI_TVM_VERSION:-0.27.0}"
export TI_TVM_VERSION

# ARM64 cross-compiler root; its bin/ is prepended to PATH.
ARM64_GCC_PATH="${ARM64_GCC_PATH:-/opt/ti/arm/gcc-aarch64-none-elf/arm-gnu-toolchain-13.2.Rel1-x86_64-aarch64-none-elf}"
CROSS_COMPILE="${CROSS_COMPILE:-aarch64-none-linux-gnu-}"

export TI_CGT_C7000_PATH TI_SYSCONFIG_ROOT PSDK_INSTALL_PATH MCU_PLUS_SDK_PATH \
       MMALIB_PATH C7X_MMA_TIDL_PATH CROSS_COMPILE IVISION_PATH
export PATH="${ARM64_GCC_PATH}/bin:${PATH}"

# ==============================================================================
# Argument parser
# ==============================================================================
BOARD=""
TIDL=""
MMALIB=""
TIDL_KERNELS=""
DDR=""
EVM_HOST="${EVM_HOST:-}"
_ARG_DSP_RUNTIME=""
_ARG_FIRMWARE=""
_ARG_X86=""
_ARG_AARCH64=""
_ARG_SETUP_VENV=""
_ARG_SETUP_PYENV=""
CLEAN=0
PYENV_NAME=""
VENV_PROMPT=""

log() { echo "[build_tvm] $*"; }
die() { echo "[build_tvm] ERROR: $*" >&2; exit 1; }

TVM_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TVM_HOME

# ------------------------------------------------------------------------------
# Python environment setup (--setup-venv / --setup-pyenv). Independent of the
# board and of every build step, so it runs before any option validation.
# Installs the Python dependencies into the active venv ($VIRTUAL_ENV).
install_python_deps() {
    command -v uv >/dev/null 2>&1 || die "uv not found on PATH (needed to install packages)"
    log "=== Installing Python dependencies into ${VIRTUAL_ENV} ==="
    uv pip install "numpy==2.5.1" "pytest==9.1.1" "pytest-isolate==0.0.17" \
        scipy psutil ml_dtypes build pandas tqdm seaborn "transformers==5.18.0" onnx
    uv pip install "torch>=2.5,<2.11" "torchvision>=0.20,<0.26" \
        --extra-index-url https://download.pytorch.org/whl/cpu
    uv pip install "torchao==0.16.0" --extra-index-url https://download.pytorch.org/whl/cpu
    uv pip install "ultralytics==8.4.14"
    # audio/quartznet_c7x.py reads LibriSpeech's parquet file and decodes its
    # FLAC audio.
    uv pip install pyarrow soundfile
}

# Exports only affect this script (and the build steps after it in the same
# run); a script cannot activate an environment in the calling shell.
activate_for_build() {
    export VIRTUAL_ENV="$(cd "$1" && pwd)"
    export PATH="${VIRTUAL_ENV}/bin:${PATH}"
}

setup_venv() {
    local venv="${VENV_BUILD:-${TVM_HOME}/.venv}"
    command -v uv >/dev/null 2>&1 || die "uv not found on PATH (needed to create the venv)"
    if [[ ! -d "$venv" ]]; then
        log "=== Creating Python venv: ${venv} (Python 3.12) ==="
        uv venv --python 3.12 --prompt "${VENV_PROMPT:-tvm-build}" "$venv"
    fi
    activate_for_build "$venv"
    install_python_deps
    log "Venv ready. Activate it in your shell with: source ${VIRTUAL_ENV}/bin/activate"
}

setup_pyenv() {
    local name="${PYENV_NAME:-tvm-build}" pyver venv
    command -v pyenv >/dev/null 2>&1 || die "pyenv not found on PATH (needed for --setup-pyenv)"
    pyenv commands | grep -qx virtualenv || die "pyenv-virtualenv plugin not installed (needed for --setup-pyenv)"
    pyenv install -s 3.12
    pyver="$(pyenv latest -k 3.12)" || die "no pyenv Python 3.12 installed"
    venv="$(pyenv root)/versions/${name}"
    if [[ ! -d "$venv" ]]; then
        log "=== Creating pyenv-virtualenv: ${name} (Python ${pyver}) ==="
        pyenv virtualenv "$pyver" "$name"
    fi
    activate_for_build "$venv"
    install_python_deps
    log "Env ready. Activate it in your shell with: pyenv activate ${name}"
    log "To build against it later without --setup-pyenv: VENV_BUILD=${VIRTUAL_ENV}"
}

# Validates --board/--tidl/--mmalib/--ddr and resolves their defaults. Sets the
# globals TIDL, MMALIB and DDR. Only needed when a build step runs.
validate_options() {
    [[ -n "$BOARD" ]] || die "--board <j722s|beagley-ai|am62d> is required"
    case "$BOARD" in
        j722s|beagley-ai|am62d) ;;
        *) die "Unsupported board '$BOARD' (expected j722s, beagley-ai or am62d)" ;;
    esac

    if [[ -z "$TIDL" ]]; then
        [[ "$BOARD" == "beagley-ai" ]] && TIDL=OFF || TIDL=ON
    fi
    TIDL="${TIDL^^}"
    [[ "$TIDL" == "ON" || "$TIDL" == "OFF" ]] || die "--tidl must be ON or OFF (got: $TIDL)"
    if [[ -z "$MMALIB" && "$BOARD" == "beagley-ai" ]]; then
        MMALIB=ON
    fi
    MMALIB="${MMALIB^^}"
    [[ -z "$MMALIB" || "$MMALIB" == "ON" || "$MMALIB" == "OFF" ]] || die "--mmalib must be ON or OFF (got: $MMALIB)"
    if [[ "$TIDL" == "ON" && "$MMALIB" == "OFF" ]]; then
        log "NOTE: --tidl ON forces MMALIB on; ignoring --mmalib OFF."
        MMALIB=ON
    fi
    if [[ "$BOARD" == "beagley-ai" && "$TIDL" == "ON" ]]; then
        log "WARNING: beagley-ai has no TIDL subgraph offload; --tidl ON is unlikely to work."
    fi
    if [[ -n "$TIDL_KERNELS" ]]; then
        TIDL_KERNELS="${TIDL_KERNELS^^}"
        [[ "$TIDL_KERNELS" == "ON" || "$TIDL_KERNELS" == "OFF" ]] || die "--tidl-kernels must be ON or OFF (got: $TIDL_KERNELS)"
    fi
    if [[ -n "$DDR" && "$BOARD" == "am62d" ]]; then
        log "WARNING: --ddr is not applicable to am62d; ignoring."
        DDR=""
    fi
}


while [[ $# -gt 0 ]]; do
    case "$1" in
        --board)       BOARD="${2:?--board needs a value}"; shift 2 ;;
        --board=*)     BOARD="${1#*=}"; shift ;;
        --tidl)        TIDL="${2:?--tidl needs a value}"; shift 2 ;;
        --tidl=*)      TIDL="${1#*=}"; shift ;;
        --mmalib)      MMALIB="${2:?--mmalib needs a value}"; shift 2 ;;
        --mmalib=*)    MMALIB="${1#*=}"; shift ;;
        --tidl-kernels)   TIDL_KERNELS="${2:?--tidl-kernels needs a value}"; shift 2 ;;
        --tidl-kernels=*) TIDL_KERNELS="${1#*=}"; shift ;;
        --ddr)         DDR="${2:?--ddr needs a value}"; shift 2 ;;
        --ddr=*)       DDR="${1#*=}"; shift ;;
        --dsp-runtime) _ARG_DSP_RUNTIME=1; shift ;;
        --firmware)    _ARG_FIRMWARE=1; shift ;;
        --x86)         _ARG_X86=1; shift ;;
        --aarch64)     _ARG_AARCH64=1; shift ;;
        --all)         _ARG_DSP_RUNTIME=1; _ARG_FIRMWARE=1; _ARG_X86=1; _ARG_AARCH64=1; shift ;;
        --setup-venv=*)  _ARG_SETUP_VENV=1; VENV_PROMPT="${1#*=}"; shift ;;
        --setup-venv)    _ARG_SETUP_VENV=1; shift
                         if [[ $# -gt 0 && "$1" != -* ]]; then VENV_PROMPT="$1"; shift; fi ;;
        --setup-pyenv=*) _ARG_SETUP_PYENV=1; PYENV_NAME="${1#*=}"; shift ;;
        --setup-pyenv)   _ARG_SETUP_PYENV=1; shift
                         if [[ $# -gt 0 && "$1" != -* ]]; then PYENV_NAME="$1"; shift; fi ;;
        --clean)       CLEAN=1; shift ;;
        --evm-host)    EVM_HOST="${2:?--evm-host needs a value}"; shift 2 ;;
        --evm-host=*)  EVM_HOST="${1#*=}"; shift ;;
        -h|--help)     sed -n '2,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *)             die "Unknown argument: $1 (see --help)" ;;
    esac
done

[[ -n "$_ARG_SETUP_VENV" && -n "$_ARG_SETUP_PYENV" ]] && die "--setup-venv and --setup-pyenv are mutually exclusive"
[[ -n "$_ARG_SETUP_VENV" ]] && setup_venv
[[ -n "$_ARG_SETUP_PYENV" ]] && setup_pyenv
# Setup flags with no build step: done, no board or tool paths needed.
if [[ -n "${_ARG_SETUP_VENV}${_ARG_SETUP_PYENV}" &&
      -z "${_ARG_DSP_RUNTIME}${_ARG_FIRMWARE}${_ARG_X86}${_ARG_AARCH64}" ]]; then
    exit 0
fi

validate_options

# ==============================================================================
# Build feature flags
# ==============================================================================
BUILD_DSP_RUNTIME="${BUILD_DSP_RUNTIME:-0}"
BUILD_FIRMWARE="${BUILD_FIRMWARE:-0}"
BUILD_X86_TVM="${BUILD_X86_TVM:-0}"
BUILD_AARCH64_TVM="${BUILD_AARCH64_TVM:-0}"

# If any explicit step flag was given, use only those steps.
if [[ -n "${_ARG_DSP_RUNTIME}${_ARG_FIRMWARE}${_ARG_X86}${_ARG_AARCH64}" ]]; then
    BUILD_DSP_RUNTIME="${_ARG_DSP_RUNTIME:-0}"
    BUILD_FIRMWARE="${_ARG_FIRMWARE:-0}"
    BUILD_X86_TVM="${_ARG_X86:-0}"
    BUILD_AARCH64_TVM="${_ARG_AARCH64:-0}"
fi

# Dependency resolution: firmware links against the DSP runtime library.
if [[ "$BUILD_FIRMWARE" -eq 1 && "$BUILD_DSP_RUNTIME" -eq 0 ]]; then
    log "INFO: --firmware requires the DSP runtime -- enabling --dsp-runtime automatically"
    BUILD_DSP_RUNTIME=1
fi

# The board runtime package: beagley-ai runs Ubuntu and ships it as a .deb,
# installed to the standard /usr paths; the other boards use the arm64 wheel.
# Same rule as src/runtime/ti_dsp/build_all.sh.
BOARD_PKG=wheel
[[ "$BOARD" == "beagley-ai" ]] && BOARD_PKG=deb

# TVM core (and the vendored patches it needs) is built only when a wheel is
# requested, since the wheels package libtvm.so. The .deb does not.
BUILD_TVM_CORE=0
if [[ "$BUILD_X86_TVM" -eq 1 || ( "$BUILD_AARCH64_TVM" -eq 1 && "$BOARD_PKG" == "wheel" ) ]]; then
    BUILD_TVM_CORE=1
fi

# ==============================================================================
# Paths
# ==============================================================================
TI_DSP_DIR="${TVM_HOME}/src/runtime/ti_dsp"
FW_DIR="${TI_DSP_DIR}/firmware/c7x"

# Deliberately not the plain `build/` name, so this never collides with a
# developer's own native TVM build in the same repo.
TVM_BUILD_DIR="build-ci-c7x"
NPROC=$(nproc 2>/dev/null || echo 8)

SSH_OPTS=(-o ConnectTimeout=5 -o StrictHostKeyChecking=no)

# Per-board artifact directory names, shared with the sub-build scripts.
# RUNTIME_SUFFIX: board+ddr (DSP runtime lib, ARM client).
# FW_SUFFIX: additionally folds in tidl/mmalib (DSP firmware).
DDR_ARGS=()
[[ -z "$DDR" ]] || DDR_ARGS=(--ddr "$DDR")

TVM_BOARD="$BOARD"
TVM_DDR="$DDR"
unset TVM_TIDL TVM_MMALIB
source "${TI_DSP_DIR}/board_build_dir.sh"
resolve_board_build_dir
RUNTIME_SUFFIX="$BUILD_SUFFIX"

# The firmware and wheel steps must agree on --tidl/--mmalib, since they pick
# the firmware build directory.
FW_TIDL_ARGS=(--tidl "$TIDL")
[[ -z "$MMALIB" ]] || FW_TIDL_ARGS+=(--mmalib "$MMALIB")
[[ -z "$TIDL_KERNELS" ]] || FW_TIDL_ARGS+=(--tidl-kernels "$TIDL_KERNELS")
WHEEL_TIDL_ARGS=("${FW_TIDL_ARGS[@]}")
TVM_TIDL="$TIDL"
TVM_MMALIB="$MMALIB"
TVM_TIDL_KERNELS="$TIDL_KERNELS"
resolve_board_build_dir
FW_SUFFIX="$BUILD_SUFFIX"

DSP_RUNTIME_LIB="${TI_DSP_DIR}/build-c7x${RUNTIME_SUFFIX}"
FW_OUT="${FW_DIR}/dsp/build${FW_SUFFIX}/c7x_compute.out"
ARM_BUILD="${FW_DIR}/arm/build${RUNTIME_SUFFIX}"

# LLVM for the TVM core build. An explicit LLVM_DIR must exist; otherwise default to
# llvm-15 when it is installed and let cmake search on its own when it is not.
LLVM_ARGS=()
if [[ -n "${LLVM_DIR:-}" ]]; then
    [[ -f "${LLVM_DIR}/LLVMConfig.cmake" ]] || die "LLVM_DIR has no LLVMConfig.cmake: ${LLVM_DIR}"
    LLVM_ARGS=(-DLLVM_DIR="${LLVM_DIR}")
elif [[ -f /usr/lib/llvm-15/cmake/LLVMConfig.cmake ]]; then
    LLVM_ARGS=(-DLLVM_DIR=/usr/lib/llvm-15/cmake)
fi

CCACHE_ARGS=()
if command -v ccache >/dev/null 2>&1; then
    CCACHE_ARGS=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
fi

# ==============================================================================
# Checks
# ==============================================================================
check_paths() {
    local missing=0
    local vars=()

    if [[ $BUILD_DSP_RUNTIME -eq 1 || $BUILD_FIRMWARE -eq 1 ]]; then
        vars+=(TI_CGT_C7000_PATH TI_SYSCONFIG_ROOT PSDK_INSTALL_PATH \
               MCU_PLUS_SDK_PATH MMALIB_PATH)
    fi
    # The TIDL libs are linked into the firmware and bundled into the x86 wheel.
    if [[ "$TIDL" == "ON" && ( $BUILD_FIRMWARE -eq 1 || $BUILD_X86_TVM -eq 1 ) ]]; then
        vars+=(C7X_MMA_TIDL_PATH)
    fi
    # Empty ARM64_GCC_PATH: use the cross-compiler already on PATH.
    if [[ -n "$ARM64_GCC_PATH" && ( $BUILD_FIRMWARE -eq 1 || $BUILD_AARCH64_TVM -eq 1 ) ]]; then
        vars+=(ARM64_GCC_PATH)
    fi

    local var path
    for var in "${vars[@]}"; do
        path="${!var:-}"
        if [[ -z "$path" || ! -e "$path" ]]; then
            echo "[build_tvm] MISSING: $var=$path" >&2
            missing=1
        fi
    done
    [[ $missing -eq 0 ]] || die "Fix missing paths above before continuing."

    if [[ $BUILD_FIRMWARE -eq 1 ]]; then
        command -v "${CROSS_COMPILE}g++" >/dev/null 2>&1 || \
            die "${CROSS_COMPILE}g++ not found on PATH (set ARM64_GCC_PATH or CROSS_COMPILE)"
    fi

    if [[ $BUILD_AARCH64_TVM -eq 1 && "$BOARD_PKG" == "deb" ]]; then
        command -v dpkg-deb >/dev/null 2>&1 || \
            die "dpkg-deb not found on PATH -- the beagley-ai board package is a .deb (apt-get install dpkg)"
    fi

    if [[ $BUILD_X86_TVM -eq 1 || ( $BUILD_AARCH64_TVM -eq 1 && "$BOARD_PKG" == "wheel" ) ]]; then
        if [[ -n "${VENV_BUILD:-}" ]]; then
            [[ -f "$VENV_BUILD/bin/activate" ]] || die "VENV_BUILD has no bin/activate: $VENV_BUILD"
            export VIRTUAL_ENV="$VENV_BUILD"
            export PATH="$VIRTUAL_ENV/bin:$PATH"
        fi
        python -c "import build" 2>/dev/null || \
            die "Python package 'build' not found -- activate a venv with it (pip install build) or set VENV_BUILD"
    fi
}

# ------------------------------------------------------------------------------
# Removes only the build directories of the steps that are about to run, and
# only for the selected board, so other boards' builds are left alone.
clean_build_dirs() {
    local dirs=()
    if [[ $BUILD_DSP_RUNTIME -eq 1 ]]; then
        dirs+=("${TI_DSP_DIR}/build-c7x-host" "${DSP_RUNTIME_LIB}")
    fi
    if [[ $BUILD_FIRMWARE -eq 1 ]]; then
        dirs+=("${FW_DIR}/dsp/build${FW_SUFFIX}" "${ARM_BUILD}")
    fi
    if [[ $BUILD_TVM_CORE -eq 1 ]]; then
        dirs+=("${TVM_HOME}/${TVM_BUILD_DIR}")
    fi

    local d
    for d in "${dirs[@]}"; do
        if [[ -e "$d" ]]; then
            log "Cleaning ${d}"
            rm -rf -- "$d"
        fi
    done
}

# ------------------------------------------------------------------------------
apply_patches() {
    log "=== Applying vendored patches ==="
    cd "$TVM_HOME"
    log "  \$ bash patches/apply.sh (in ${TVM_HOME})"
    bash patches/apply.sh
}

# ------------------------------------------------------------------------------
build_tvm_core() {
    log "=== Building TVM core (${TVM_BUILD_DIR}) ==="
    cd "$TVM_HOME"
    mkdir -p "$TVM_BUILD_DIR"
    cp cmake/config.cmake "$TVM_BUILD_DIR/"
    log "  \$ cmake -G Ninja ${CCACHE_ARGS[*]} ${LLVM_ARGS[*]} .. (in ${TVM_BUILD_DIR})"
    ( cd "$TVM_BUILD_DIR" && cmake -G Ninja "${CCACHE_ARGS[@]}" "${LLVM_ARGS[@]}" .. )
    log "  \$ ninja -j${NPROC} (in ${TVM_BUILD_DIR})"
    ( cd "$TVM_BUILD_DIR" && ninja -j"${NPROC}" )
    log "TVM core: $(ls "${TVM_BUILD_DIR}/lib/")"
}

# ------------------------------------------------------------------------------
build_dsp_runtime() {
    cd "${TI_DSP_DIR}"

    # c7x_host is host emulation and does not depend on board identity; it
    # goes into the unsuffixed build-c7x-host dir the test harness looks for,
    # so --board is intentionally not passed here.
    log "=== Building DSP runtime (c7x_host, board-independent emulation) ==="
    log "  \$ bash build_runtime.sh c7x_host (in ${TI_DSP_DIR})"
    bash build_runtime.sh c7x_host

    log "=== Building DSP runtime (c7x, board=${BOARD}) ==="
    log "  \$ bash build_runtime.sh c7x --board ${BOARD} ${DDR_ARGS[*]} (in ${TI_DSP_DIR})"
    bash build_runtime.sh c7x --board "$BOARD" "${DDR_ARGS[@]}"
    log "DSP runtime: $(ls "${DSP_RUNTIME_LIB}"/libtvm_dsp_runtime_c7x*.a)"
}

# ------------------------------------------------------------------------------
build_firmware() {
    log "=== Building C7x DSP firmware (c7x_compute.out, board=${BOARD}) ==="
    log "  \$ ./build.sh --board ${BOARD} ${DDR_ARGS[*]} ${FW_TIDL_ARGS[*]} (in ${FW_DIR}/dsp)"
    ( cd "${FW_DIR}/dsp" && ./build.sh --board "$BOARD" "${DDR_ARGS[@]}" "${FW_TIDL_ARGS[@]}" )
    log "DSP firmware: $(ls "${FW_OUT}")"

    log "=== Building ARM client (c7x_compute + libc7x_arm_runtime.so) ==="
    log "  \$ ./build.sh --board ${BOARD} ${DDR_ARGS[*]} (in ${FW_DIR}/arm)"
    ( cd "${FW_DIR}/arm" && ./build.sh --board "$BOARD" "${DDR_ARGS[@]}" )
    log "ARM client: $(ls "${ARM_BUILD}/c7x_compute" "${ARM_BUILD}/libc7x_arm_runtime.so")"

    if [[ -z "$EVM_HOST" ]]; then
        log "EVM_HOST not set -- skipping deploy. To deploy, re-run with --evm-host <host>"
        return 0
    fi

    # The .deb installs the firmware, CLI and library under /usr. Copying them
    # to /usr/local as well would leave a second set that dpkg doesn't manage
    # and that comes first on PATH and in the loader's search.
    if [[ "$BOARD_PKG" == "deb" ]]; then
        log "beagley-ai: the firmware and ARM client are deployed with the board .deb, not"
        log "copied -- build and copy it with --aarch64 --evm-host ${EVM_HOST}."
        return 0
    fi

    log "Deploying DSP firmware to ${EVM_HOST} ..."
    log "  \$ ./deploy-c7x.sh --board ${BOARD} --host ${EVM_HOST} ${FW_OUT} (in ${FW_DIR})"
    ( cd "${FW_DIR}" && ./deploy-c7x.sh --board "$BOARD" --host "$EVM_HOST" "${FW_OUT}" ) || \
        die "DSP firmware deploy to ${EVM_HOST} failed."

    log "Deploying ARM client to ${EVM_HOST} ..."
    log "  \$ ./build.sh --board ${BOARD} ${DDR_ARGS[*]} --host root@${EVM_HOST} deploy (in ${FW_DIR}/arm)"
    ( cd "${FW_DIR}/arm" && ./build.sh --board "$BOARD" "${DDR_ARGS[@]}" --host "root@${EVM_HOST}" deploy ) || \
        die "ARM client deploy to ${EVM_HOST} failed."
    log "Deployed. Reboot the EVM to load the new DSP firmware."
}

# ------------------------------------------------------------------------------
# The x86 wheel with TIDL bundles python/tvm/data/ti_dsp/tidl, which is staged
# from the built c7x-mma-tidl tree (stage_tidl_tools.sh); build_wheel.sh stops
# if it is missing. beagley-ai has no TIDL.
stage_tidl_tools() {
    [[ "$TIDL" == "ON" && "$BOARD" != "beagley-ai" ]] || return 0
    log "=== Staging TIDL tools directory (board=${BOARD}) ==="
    log "  \$ bash build_runtime.sh tidl-tools --board ${BOARD} (in ${TI_DSP_DIR})"
    ( cd "${TI_DSP_DIR}" && bash build_runtime.sh tidl-tools --board "$BOARD" )
}

# ------------------------------------------------------------------------------
build_x86_wheel() {
    log "=== Building TVM x86 wheel (model compilation host) ==="
    cd "$TVM_HOME"
    stage_tidl_tools
    log "  \$ bash packaging/ti_dsp/build_wheel.sh --target x86 --board ${BOARD} ${DDR_ARGS[*]} ${WHEEL_TIDL_ARGS[*]} --tvm-build-dir ${TVM_BUILD_DIR}"
    bash packaging/ti_dsp/build_wheel.sh --target x86 \
        --board "$BOARD" "${DDR_ARGS[@]}" "${WHEEL_TIDL_ARGS[@]}" --tvm-build-dir "$TVM_BUILD_DIR"
    log "x86 wheel: $(ls "${TVM_HOME}"/packaging/ti_dsp/staging-x86/dist/*.whl | tail -1)"
    log "Use platform name \"${BOARD}\" when compiling models."
}

# ------------------------------------------------------------------------------
# beagley-ai's board runtime: firmware, ARM client, runtime library, header and
# Python API in one .deb, built from the firmware step's output.
build_board_deb() {
    log "=== Building the board runtime .deb (beagley-ai, on-device inference) ==="
    cd "$TVM_HOME"
    log "  \$ bash packaging/ti_dsp/build_wheel.sh --target deb --board ${BOARD} ${DDR_ARGS[*]} ${WHEEL_TIDL_ARGS[*]}"
    bash packaging/ti_dsp/build_wheel.sh --target deb \
        --board "$BOARD" "${DDR_ARGS[@]}" "${WHEEL_TIDL_ARGS[@]}"
    local deb
    deb=$(ls -t "${TVM_HOME}"/packaging/ti_dsp/staging-deb/dist/*.deb 2>/dev/null | head -1)
    [[ -n "$deb" ]] || die ".deb not found in ${TVM_HOME}/packaging/ti_dsp/staging-deb/dist"
    log ".deb: ${deb}"

    if [[ -n "$EVM_HOST" ]]; then
        log "Copying .deb to ${EVM_HOST} ..."
        log "  \$ scp ${SSH_OPTS[*]} ${deb} root@${EVM_HOST}:/tmp/"
        scp "${SSH_OPTS[@]}" "$deb" "root@${EVM_HOST}:/tmp/" || \
            die ".deb copy to ${EVM_HOST} failed."
        log "On the EVM run:  apt-get install -y /tmp/$(basename "$deb") && reboot"
    else
        log "EVM_HOST not set -- copy the .deb manually and install it with apt:"
        log "  scp ${deb} root@<evm>:/tmp/"
        log "  ssh root@<evm> 'apt-get install -y /tmp/$(basename "$deb") && reboot'"
    fi
}

# ------------------------------------------------------------------------------
build_aarch64_wheel() {
    log "=== Building TVM arm64 wheel (on-device inference) ==="
    cd "$TVM_HOME"
    log "  \$ bash packaging/ti_dsp/build_wheel.sh --target arm64 --board ${BOARD} ${DDR_ARGS[*]} ${WHEEL_TIDL_ARGS[*]} --tvm-build-dir ${TVM_BUILD_DIR}"
    bash packaging/ti_dsp/build_wheel.sh --target arm64 \
        --board "$BOARD" "${DDR_ARGS[@]}" "${WHEEL_TIDL_ARGS[@]}" --tvm-build-dir "$TVM_BUILD_DIR"
    local wheel
    wheel=$(ls "${TVM_HOME}"/packaging/ti_dsp/staging-arm64/dist/*.whl 2>/dev/null | tail -1)
    [[ -n "$wheel" ]] || die "arm64 wheel not found in ${TVM_HOME}/packaging/ti_dsp/staging-arm64/dist"
    log "arm64 wheel: ${wheel}"

    if [[ -n "$EVM_HOST" ]]; then
        log "Copying wheel to ${EVM_HOST} ..."
        log "  \$ scp ${SSH_OPTS[*]} ${wheel} root@${EVM_HOST}:."
        scp "${SSH_OPTS[@]}" "$wheel" "root@${EVM_HOST}:." || \
            die "Wheel copy to ${EVM_HOST} failed."
        log "On the EVM run:  pip install $(basename "$wheel")"
    else
        log "EVM_HOST not set -- copy the wheel manually:"
        log "  scp ${wheel} root@<evm>:."
    fi
}

# ==============================================================================
# Main
# ==============================================================================
check_paths

log "board=$BOARD tidl=$TIDL ddr=${DDR:-default} evm=${EVM_HOST:-<none>}"
log "steps: dsp-runtime=$BUILD_DSP_RUNTIME firmware=$BUILD_FIRMWARE x86=$BUILD_X86_TVM aarch64=$BUILD_AARCH64_TVM (board package: $BOARD_PKG)"
log "TI_CGT_C7000_PATH=$TI_CGT_C7000_PATH"
log "TI_SYSCONFIG_ROOT=$TI_SYSCONFIG_ROOT"
log "PSDK_INSTALL_PATH=$PSDK_INSTALL_PATH"
log "MCU_PLUS_SDK_PATH=$MCU_PLUS_SDK_PATH"
log "MMALIB_PATH=$MMALIB_PATH"
log "C7X_MMA_TIDL_PATH=$C7X_MMA_TIDL_PATH"
log "ARM64_GCC_PATH=$ARM64_GCC_PATH"
log "CROSS_COMPILE=$CROSS_COMPILE"
log "LLVM: ${LLVM_ARGS[*]:-<cmake default search>}"

[[ $CLEAN -eq 1 ]] && clean_build_dirs

[[ $BUILD_DSP_RUNTIME -eq 1 ]] && build_dsp_runtime
[[ $BUILD_FIRMWARE    -eq 1 ]] && build_firmware
if [[ $BUILD_TVM_CORE -eq 1 ]]; then
    apply_patches
    build_tvm_core
fi
[[ $BUILD_X86_TVM     -eq 1 ]] && build_x86_wheel
if [[ $BUILD_AARCH64_TVM -eq 1 ]]; then
    if [[ "$BOARD_PKG" == "deb" ]]; then build_board_deb; else build_aarch64_wheel; fi
fi

log "=== All requested builds complete ==="
