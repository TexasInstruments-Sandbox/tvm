#!/bin/bash
# Build the full C7x DSP stack -- TVM core, DSP runtime, firmware, and
# ARM client -- for one target board in a single invocation.
#
# Meant to be handed to `docker/bash.sh <ci-image> -- bash
# src/runtime/ti_dsp/build_all.sh ...` so it runs against the
# bind-mounted repo inside the ci_c7x container, but nothing here is
# docker-specific -- it runs the same way directly on a host with the TI
# toolchain/SDKs already on PATH/env, matching this project's own Build
# instructions.
#
# Usage:
#   src/runtime/ti_dsp/build_all.sh --board <j722s|beagley-ai|am62d>
#       [--ddr <4gb|8gb>] [--tidl <ON|OFF>] [--wheels]
#
# --wheels additionally builds the x86 compile wheel and the board runtime
# package: a .deb for beagley-ai, the arm64 wheel for j722s. Off by
# default: packaging/ti_dsp/build_wheel.sh predates --board support and
# hardcodes unsuffixed build/ directory names, so --wheels has to bridge
# to it via symlinks (see below) -- more moving parts than the plain
# artifact build, so it's opt-in rather than the default path.
#
# Board-specific TIDL/MMALIB linkage follows this project's convention:
# beagley-ai always builds --tidl OFF --mmalib ON (no TIDL subgraph
# offload on that board). j722s/am67a and am62d use
# firmware/c7x/dsp/build.sh's own default (--tidl ON, which forces TIDL's
# standalone kernels and --mmalib ON too); am62d links TIDL from a
# c7x-mma-tidl tree built with build_j722s.sh --soc am62a (located by
# C7X_MMA_TIDL_PATH, else ${PSDK_INSTALL_PATH}/c7x-mma-tidl) -- the same
# firmware the am62d Jenkins job builds. --tidl OFF is still accepted for
# am62d (build.sh keeps the standalone kernels on there). --wheels builds
# both wheels for every board; the am62d arm64 inference wheel builds but
# has not been validated on a board yet.
#
# j722s and am62d also stage the TIDL tools directory (build_runtime.sh
# tidl-tools) that TIDL offload reads when compiling, from C7X_MMA_TIDL_PATH
# and PSDK_INSTALL_PATH. am62d needs the AM62A PC libs (build_am62d.sh) and
# its MMALIB (MMALIB_PATH); beagley-ai has no TIDL, so it skips this step.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TVM_HOME="$(cd "$SCRIPT_DIR/../../.." && pwd)"

TVM_BOARD=""
TVM_DDR=""
TVM_TIDL=""
BUILD_WHEELS=0
# Deliberately not the plain `build/` name, so this script never
# collides with a developer's own native (non-container) TVM build in
# the same bind-mounted repo.
TVM_BUILD_DIR="build-ci-c7x"
NPROC=$(nproc 2>/dev/null || echo 8)

while [ $# -gt 0 ]; do
    case "$1" in
        --board) TVM_BOARD="$2"; shift 2 ;;
        --board=*) TVM_BOARD="${1#*=}"; shift ;;
        --ddr) TVM_DDR="$2"; shift 2 ;;
        --ddr=*) TVM_DDR="${1#*=}"; shift ;;
        --tidl) TVM_TIDL="$2"; shift 2 ;;
        --tidl=*) TVM_TIDL="${1#*=}"; shift ;;
        --wheels) BUILD_WHEELS=1; shift ;;
        -h|--help) sed -n '2,27p' "$0"; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

if [ -z "$TVM_BOARD" ]; then
    echo "Error: --board <j722s|beagley-ai|am62d> is required" >&2
    exit 1
fi

if [ -n "$TVM_TIDL" ] && [ "$TVM_TIDL" != "ON" ] && [ "$TVM_TIDL" != "OFF" ]; then
    echo "Error: --tidl must be ON or OFF (got: $TVM_TIDL)" >&2
    exit 1
fi

DDR_ARGS=()
[ -n "$TVM_DDR" ] && DDR_ARGS=(--ddr "$TVM_DDR")

# Explicit --tidl wins; otherwise only beagley-ai needs an override
# (TIDL OFF). beagley-ai always links MMALIB directly.
FW_TIDL_ARGS=()
if [ "$TVM_BOARD" = "beagley-ai" ]; then
    FW_TIDL_ARGS=(--tidl "${TVM_TIDL:-OFF}" --mmalib ON)
elif [ -n "$TVM_TIDL" ]; then
    FW_TIDL_ARGS=(--tidl "$TVM_TIDL")
fi

# Speeds up repeat TVM core builds (e.g. the GitHub Actions wheel-build
# workflow, which persists CCACHE_DIR across runs) wherever ccache
# happens to be installed; a no-op everywhere else, including Jenkins.
CCACHE_ARGS=()
if command -v ccache >/dev/null 2>&1; then
    CCACHE_ARGS=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
fi

echo "=== [1/5] Apply vendored patches ==="
bash patches/apply.sh

echo "=== [2/5] TVM core ==="
mkdir -p "$TVM_BUILD_DIR"
cp cmake/config.cmake "$TVM_BUILD_DIR/"
( cd "$TVM_BUILD_DIR" && cmake -G Ninja "${CCACHE_ARGS[@]}" .. && ninja -j${NPROC} )

echo "=== [3/5] DSP runtime (c7x_host, board-independent emulation) ==="
# c7x_host is host emulation and does not depend on board identity; build it
# into the unsuffixed build-c7x-host dir that the test harness
# (tests/ti-dsp-runtime/dsp-cpp/CMakeLists.txt) looks for.  Passing --board
# here would suffix the dir (build-c7x-host-<board>-<ddr>) and leave the
# tests unable to find libtvm_dsp_runtime_c7x_host.a.
( cd src/runtime/ti_dsp && bash build_runtime.sh c7x_host )

echo "=== [4/5] DSP runtime (c7x, board=$TVM_BOARD) ==="
( cd src/runtime/ti_dsp && bash build_runtime.sh c7x --board "$TVM_BOARD" "${DDR_ARGS[@]}" )

if { [ "$TVM_BOARD" = "j722s" ] || [ "$TVM_BOARD" = "am62d" ]; } && [ "$TVM_TIDL" != "OFF" ]; then
    echo "=== [4b/5] TIDL tools directory (board=$TVM_BOARD) ==="
    ( cd src/runtime/ti_dsp && bash build_runtime.sh tidl-tools --board "$TVM_BOARD" )
fi

echo "=== [5/5] Firmware + ARM client (board=$TVM_BOARD) ==="
( cd src/runtime/ti_dsp/firmware/c7x/dsp && \
  ./build.sh --board "$TVM_BOARD" "${DDR_ARGS[@]}" "${FW_TIDL_ARGS[@]}" )
( cd src/runtime/ti_dsp/firmware/c7x/arm && ./build.sh --board "$TVM_BOARD" )

if [ "$BUILD_WHEELS" -eq 0 ]; then
    echo "Done."
    exit 0
fi

echo "=== Wheels ==="
# `build` (for `python -m build`) lives in a venv baked into the image
# at /opt/venv-build -- not created here in the mounted repo, so there's
# no leftover-venv state to clean up between runs and no risk of it
# ending up inside the repo checkout, and nothing here needs network
# access. See docker/Dockerfile.ci_c7x.
export VIRTUAL_ENV=/opt/venv-build
export PATH="$VIRTUAL_ENV/bin:$PATH"

# build_wheel.sh resolves the DSP runtime/firmware/ARM-client paths it
# packages via its own --board/--ddr/--mmalib (mirroring board_build_dir.sh,
# the same file the builds above used) -- pass through the same board this
# script just built for, or it silently defaults to j722s/8gb and looks
# for artifacts in the wrong build-<board>-<ddr>[-tidl-*-mmalib-*] directory.
# `build/lib/libtvm_{runtime,compiler}.so` is the one path it still expects unsuffixed.
ln -sfn "$TVM_BUILD_DIR" build
BOARD_WHEEL_ARGS=(--board "$TVM_BOARD" "${DDR_ARGS[@]}")
WHEEL_TIDL_ARGS=()
[ "$TVM_BOARD" = "beagley-ai" ] && WHEEL_TIDL_ARGS=(--tidl OFF --mmalib ON)

# The board runtime: beagley-ai ships it as a .deb, j722s and am62d as the arm64 wheel.
BOARD_PKG_TARGET=arm64
[ "$TVM_BOARD" = "beagley-ai" ] && BOARD_PKG_TARGET=deb

bash packaging/ti_dsp/build_wheel.sh --target x86 "${BOARD_WHEEL_ARGS[@]}" "${WHEEL_TIDL_ARGS[@]}"
bash packaging/ti_dsp/build_wheel.sh --target "$BOARD_PKG_TARGET" "${BOARD_WHEEL_ARGS[@]}" "${WHEEL_TIDL_ARGS[@]}"

echo "Done. Packages in packaging/ti_dsp/staging-{x86,${BOARD_PKG_TARGET}}/dist/"
