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
#   src/runtime/ti_dsp/build_all.sh --board <j722s-evm|beagley-ai|am62d>
#       [--ddr <4gb|8gb>] [--wheels]
#
# --wheels additionally builds the x86/arm64 packaging wheels. Off by
# default: packaging/ti_dsp/build_wheel.sh predates --board support and
# hardcodes unsuffixed build/ directory names, so --wheels has to bridge
# to it via symlinks (see below) -- more moving parts than the plain
# artifact build, so it's opt-in rather than the default path.
#
# Board-specific TIDL/MMALIB linkage follows this project's convention:
# beagley-ai always builds --tidl OFF --mmalib ON (no TIDL subgraph
# offload on that board); am62d builds the same way, so USE_TIDL_IMPORT is
# off, but build.sh turns USE_TIDL_KERNELS on for it, linking TIDL's
# standalone kernels from a c7x-mma-tidl tree built with build_j722s.sh --soc
# am62a (located by C7X_MMA_TIDL_PATH, else ${PSDK_INSTALL_PATH}/c7x-mma-tidl) -- the same
# firmware the am62d Jenkins job builds. j722s-evm/am67a uses
# firmware/c7x/dsp/build.sh's own default (--tidl ON, which forces --mmalib
# ON too). --wheels is rejected for am62d, whose arm64 inference wheel is
# not validated.
#
# j722s-evm also stages the TIDL tools directory (build_runtime.sh
# tidl-tools) that TIDL offload reads when compiling, from C7X_MMA_TIDL_PATH
# and PSDK_INSTALL_PATH. It is J722S-only, so am62d skips it.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TVM_HOME="$(cd "$SCRIPT_DIR/../../.." && pwd)"

TVM_BOARD=""
TVM_DDR=""
BUILD_WHEELS=0
# Deliberately not the plain `build/` name, so this script never
# collides with a developer's own native (non-container) TVM build in
# the same bind-mounted repo.
TVM_BUILD_DIR="build-ci-c7x"

while [ $# -gt 0 ]; do
    case "$1" in
        --board) TVM_BOARD="$2"; shift 2 ;;
        --board=*) TVM_BOARD="${1#*=}"; shift ;;
        --ddr) TVM_DDR="$2"; shift 2 ;;
        --ddr=*) TVM_DDR="${1#*=}"; shift ;;
        --wheels) BUILD_WHEELS=1; shift ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

if [ -z "$TVM_BOARD" ]; then
    echo "Error: --board <j722s-evm|beagley-ai|am62d> is required" >&2
    exit 1
fi

if [ "$TVM_BOARD" = "am62d" ] && [ "$BUILD_WHEELS" -eq 1 ]; then
    echo "Error: --wheels is not supported for --board am62d yet" >&2
    exit 1
fi

DDR_ARGS=()
[ -n "$TVM_DDR" ] && DDR_ARGS=(--ddr "$TVM_DDR")

# beagley-ai and am62d need an explicit TIDL/MMALIB override: neither
# offloads subgraphs to TIDL. am62d still links TIDL's standalone kernels,
# which build.sh enables for it by default.
FW_TIDL_ARGS=()
case "$TVM_BOARD" in
    beagley-ai|am62d) FW_TIDL_ARGS=(--tidl OFF --mmalib ON) ;;
esac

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
( cd "$TVM_BUILD_DIR" && cmake -G Ninja "${CCACHE_ARGS[@]}" .. && ninja )

echo "=== [3/5] DSP runtime (c7x_host, board-independent emulation) ==="
# c7x_host is host emulation and does not depend on board identity; build it
# into the unsuffixed build-c7x-host dir that the test harness
# (tests/ti-dsp-runtime/dsp-cpp/CMakeLists.txt) looks for.  Passing --board
# here would suffix the dir (build-c7x-host-<board>-<ddr>) and leave the
# tests unable to find libtvm_dsp_runtime_c7x_host.a.
( cd src/runtime/ti_dsp && bash build_runtime.sh c7x_host )

echo "=== [4/5] DSP runtime (c7x, board=$TVM_BOARD) ==="
( cd src/runtime/ti_dsp && bash build_runtime.sh c7x --board "$TVM_BOARD" "${DDR_ARGS[@]}" )

if [ "$TVM_BOARD" = "j722s-evm" ]; then
    echo "=== [4b/5] TIDL tools directory ==="
    ( cd src/runtime/ti_dsp && bash build_runtime.sh tidl-tools )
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
# script just built for, or it silently defaults to j722s-evm/8gb and looks
# for artifacts in the wrong build-<board>-<ddr>[-tidl-*-mmalib-*] directory.
# `build/lib/libtvm_{runtime,compiler}.so` is the one path it still expects unsuffixed.
ln -sfn "$TVM_BUILD_DIR" build
BOARD_WHEEL_ARGS=(--board "$TVM_BOARD" "${DDR_ARGS[@]}")
WHEEL_TIDL_ARGS=()
[ "$TVM_BOARD" = "beagley-ai" ] && WHEEL_TIDL_ARGS=(--tidl OFF --mmalib ON)

bash packaging/ti_dsp/build_wheel.sh --target x86 "${BOARD_WHEEL_ARGS[@]}" "${WHEEL_TIDL_ARGS[@]}"
bash packaging/ti_dsp/build_wheel.sh --target arm64 "${BOARD_WHEEL_ARGS[@]}" "${WHEEL_TIDL_ARGS[@]}"

echo "Done. Wheels in packaging/ti_dsp/staging-{x86,arm64}/dist/"
