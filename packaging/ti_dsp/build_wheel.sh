#!/bin/bash
# Build TVM TI C7x DSP wheels from pre-built artifacts.
#
# Three package variants:
#   x86   (default)  ti_tvm (linux_x86_64) wheel  — full compilation toolchain
#   arm64            ti_tvm (linux_aarch64) wheel — minimal on-board inference
#                    runtime (j722s, am62d)
#   deb              tvm-ti-c7x-inference .deb    — the same runtime as a Debian
#                    package for beagley-ai, installed to the standard /usr
#                    paths (firmware, CLI, runtime library, header, Python)
#
# Prerequisites:
#   - TVM built (cmake + ninja) with libtvm_runtime.so and libtvm_compiler.so
#     in <tvm-build-dir>/lib/ (--tvm-build-dir, default: build, relative to
#     $TVM_HOME; build_all.sh and build_tvm.sh pass build-ci-c7x)
#   - DSP runtime built: build_runtime.sh c7x_host && build_runtime.sh c7x
#   - Firmware built: firmware/c7x/dsp/build.sh && firmware/c7x/arm/build.sh
#   - TIDL .so built (x86 wheel only, and only when --tidl ON, the default --
#     matches firmware/c7x/dsp/build.sh's own --tidl convention. beagley-ai
#     firmware is always built --tidl OFF, so its x86 wheel needs --tidl OFF
#     here too; no TIDL bridge/source files get bundled in that case)
#   - Python packages: pip install build (wheels); dpkg-deb (--target deb)
#
# Usage:
#   bash packaging/ti_dsp/build_wheel.sh                       # x86 compile wheel
#   bash packaging/ti_dsp/build_wheel.sh --target arm64         # aarch64 inference wheel
#   bash packaging/ti_dsp/build_wheel.sh --tidl OFF              # x86 wheel, no TIDL
#   bash packaging/ti_dsp/build_wheel.sh --target arm64 \
#        --board beagley-ai --tidl OFF --mmalib ON              # beagley-ai x86 wheel (same flags)
#   bash packaging/ti_dsp/build_wheel.sh --target deb \
#        --board beagley-ai --tidl OFF --mmalib ON              # beagley-ai inference .deb
#   bash packaging/ti_dsp/build_wheel.sh --board am62d        # am62d compile wheel
#   bash packaging/ti_dsp/build_wheel.sh --target arm64 --board am62d  # am62d inference wheel
#
# --board/--ddr (default: j722s/8gb, same as the underlying build
# scripts) select which board's pre-built artifacts get packaged -- see
# board_build_dir.sh for the build-dir naming this mirrors. beagley-ai
# firmware is always built --tidl OFF --mmalib ON (see
# firmware/c7x/dsp/build.sh), so pass the same two flags here too when
# packaging for that board, or the DSP firmware check_file below looks in
# the wrong build-<board>-<ddr>[-tidl-*-mmalib-*] dir.
#
# Each wheel bundles one board's runtime library and firmware (and, for x86,
# TIDL tools), so the board goes into the PEP 440 local version label
# (ti_tvm 0.27.0+am62d). Every board and both variants share the distribution
# name ti_tvm and install the same "tvm" package, so pip treats them as
# versions of one package: installing one board's wheel replaces another's.
# The x86 and arm64 wheels differ by platform tag only.
#
# The x86 wheel vendors tvm_ffi (built from 3rdparty/tvm-ffi, the version tvm libs
# were compiled against) instead of depending on PyPI's apache-tvm-ffi. Its Cython
# extension is CPython-version specific, so that wheel is tagged for the Python
# that runs this script. The arm64 wheel does not use tvm_ffi.
#
# Environment variables:
#   TVM_HOME           - TVM repo root (default: script's grandparent dir)
#   TI_TVM_VERSION     - Wheel version before the +<board> label, e.g. 1.2.0
#                        (default: __version__ in python/tvm/libinfo.py)
#   STRIP_LIBS         - Strip debug symbols from .so files (default: 1)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TVM_HOME="${TVM_HOME:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
STRIP_LIBS="${STRIP_LIBS:-1}"
DSP_RT="$TVM_HOME/src/runtime/ti_dsp"

# --- Parse arguments ---
TARGET="x86"
TIDL="ON"
TVM_BOARD=""
TVM_DDR=""
TVM_MMALIB=""
TVM_TIDL_KERNELS=""
TVM_BUILD_DIR="build"
while [ $# -gt 0 ]; do
    case "$1" in
        --target) TARGET="$2"; shift 2 ;;
        --tidl) TIDL="$2"; shift 2 ;;
        --board) TVM_BOARD="$2"; shift 2 ;;
        --ddr) TVM_DDR="$2"; shift 2 ;;
        --mmalib) TVM_MMALIB="$2"; shift 2 ;;
        --tidl-kernels) TVM_TIDL_KERNELS="$2"; shift 2 ;;
        --tvm-build-dir) TVM_BUILD_DIR="$2"; shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# TVM core build dir holding lib/libtvm_*.so; relative paths are under
# $TVM_HOME.
[[ "$TVM_BUILD_DIR" = /* ]] || TVM_BUILD_DIR="$TVM_HOME/$TVM_BUILD_DIR"
TVM_LIB_DIR="$TVM_BUILD_DIR/lib"

if [[ "$TARGET" != "x86" && "$TARGET" != "arm64" && "$TARGET" != "deb" ]]; then
    echo "ERROR: --target must be x86, arm64 or deb (got: $TARGET)"
    exit 1
fi

if [[ "$TIDL" != "ON" && "$TIDL" != "OFF" ]]; then
    echo "ERROR: --tidl must be ON or OFF (got: $TIDL)"
    exit 1
fi

# beagley-ai runs Ubuntu, so its board runtime ships as a .deb; the other
# boards keep the arm64 wheel. One install method per board.
if [[ "$TARGET" == "deb" && "$TVM_BOARD" != "beagley-ai" ]]; then
    echo "ERROR: --target deb is only for --board beagley-ai"
    exit 1
fi
if [[ "$TARGET" == "arm64" && "$TVM_BOARD" == "beagley-ai" ]]; then
    echo "ERROR: beagley-ai's board runtime is the .deb: use --target deb"
    exit 1
fi

# Board/ddr -> build-dir suffix, shared with build_runtime.sh and the
# firmware/c7x/{dsp,arm} build scripts so this always agrees on where a
# given board's artifacts live. RUNTIME_SUFFIX (board+ddr only) matches
# the DSP runtime lib and ARM client build dirs; FW_SUFFIX additionally
# folds in --tidl/mmalib, matching the DSP firmware build dir -- the two
# differ whenever --tidl is OFF.
source "$DSP_RT/board_build_dir.sh"
resolve_board_build_dir
RUNTIME_SUFFIX="$BUILD_SUFFIX"
BOARD_DDR_DESC="board=$BOARD ddr=$DDR"
TVM_TIDL="$TIDL"
TVM_TIDL_KERNELS="$TVM_TIDL_KERNELS"
resolve_board_build_dir
FW_SUFFIX="$BUILD_SUFFIX"

# Prefer the manifest the firmware build wrote next to c7x_compute.out; fall
# back to one derived from this script's flags for firmware built before
# manifests existed.
copy_firmware_manifest() {
    local built="$DSP_RT/firmware/c7x/dsp/build${FW_SUFFIX}/manifest.json"
    if [ -f "$built" ]; then
        cp "$built" "$1"
    else
        write_firmware_manifest "$1"
    fi
}

# Use separate staging dirs so both can coexist
STAGING="$SCRIPT_DIR/staging-${TARGET}"

check_file() {
    if [ ! -f "$1" ]; then
        echo "ERROR: Required file not found: $1"
        echo "  $2"
        exit 1
    fi
}

# Stamp board identity into the staged pyproject.toml: distribution name,
# version (local label; "-" is not allowed there, so beagley-ai -> beagley.ai,
# the form pip normalizes it to anyway) and description.
stamp_pyproject() {
    local pyproject="$1"
    DIST_NAME="ti_tvm"
    FULL_VERSION="$(get_version)+${BOARD//-/.}"
    sed -i \
        -e "s/^name = .*/name = \"${DIST_NAME}\"/" \
        -e "s/^version = .*/version = \"${FULL_VERSION}\"/" \
        -e "s/^description = \"\(.*\)\"/description = \"\1 [board=${BOARD} ddr=${DDR} tidl=${TIDL}]\"/" \
        "$pyproject"
    echo "  Package: $DIST_NAME"
    echo "  Version: $FULL_VERSION"
}

get_version() {
    if [ -n "${TI_TVM_VERSION:-}" ]; then
        # The board is appended as the local label, so none may be given here.
        if ! python3 -c "
import sys
from packaging.version import Version
v = Version(sys.argv[1])
sys.exit(1 if v.local else 0)" "$TI_TVM_VERSION" 2>/dev/null; then
            echo "ERROR: TI_TVM_VERSION='$TI_TVM_VERSION' is not a valid PEP 440 version" \
                 "without a +<local> part (the board is added automatically)." >&2
            exit 1
        fi
        echo "$TI_TVM_VERSION"
        return
    fi
    python3 -c "
import re, pathlib
text = pathlib.Path('$TVM_HOME/python/tvm/libinfo.py').read_text()
m = re.search(r'__version__\s*=\s*\"([^\"]+)\"', text)
print(m.group(1))
"
}

# =====================================================================
# x86 compile wheel
# =====================================================================
build_x86() {
    echo "=== ti_tvm ${BOARD} wheel (x86) ==="
    echo "  TVM_HOME:      $TVM_HOME"
    echo "  TVM libs:      $TVM_LIB_DIR"
    echo "  TIDL:          $TIDL"
    echo "  $BOARD_DDR_DESC"
    echo ""

    # --- Validate ---
    check_file "$TVM_LIB_DIR/libtvm_runtime.so" \
        "Build TVM first: cd $TVM_BUILD_DIR && cmake -G Ninja .. && ninja, or pass --tvm-build-dir"
    check_file "$TVM_LIB_DIR/libtvm_runtime_extra.so" \
        "Build TVM first with USE_SORT=ON: cd $TVM_BUILD_DIR && cmake -G Ninja .. && ninja"
    check_file "$TVM_LIB_DIR/libtvm_compiler.so" \
        "Build TVM first: cd $TVM_BUILD_DIR && cmake -G Ninja .. && ninja, or pass --tvm-build-dir"
    check_file "$DSP_RT/build-c7x-host/libtvm_dsp_runtime_c7x_host.a" \
        "Build DSP runtime: bash build_runtime.sh c7x_host"
    check_file "$DSP_RT/build-c7x${RUNTIME_SUFFIX}/libtvm_dsp_runtime_c7x.a" \
        "Build DSP runtime: bash build_runtime.sh c7x --board $BOARD --ddr $DDR"
    check_file "$DSP_RT/firmware/c7x/dsp/build${FW_SUFFIX}/c7x_compute.out" \
        "Build firmware: cd firmware/c7x/dsp && ./build.sh --board $BOARD --ddr $DDR --tidl $TIDL"
    check_file "$DSP_RT/firmware/c7x/arm/build${RUNTIME_SUFFIX}/c7x_compute" \
        "Build ARM client: cd firmware/c7x/arm && ./build.sh --board $BOARD --ddr $DDR"

    # TIDL tools directory: staged into the source tree by
    # build_runtime.sh tidl-tools (packaging/ti_dsp/stage_tidl_tools.sh), and
    # packaged as-is with the rest of python/tvm, so a wheel and a source
    # tree use the same files.
    TIDL_TOOLS_SRC="$TVM_HOME/python/tvm/data/ti_dsp/tidl"
    if [ "$TIDL" = "ON" ]; then
        for f in tidl_model_import_relax.so tidl_model_custom_import.so \
                 tidl_tools/PC_dsp_test_dl_algo.out tidl_tools/ti_cnnperfsim.out \
                 tidl_tools/device_config.cfg \
                 host/libtidl_api_host.a; do
            check_file "$TIDL_TOOLS_SRC/$f" \
                "Stage the TIDL tools: cd src/runtime/ti_dsp && bash build_runtime.sh tidl-tools (or pass --tidl OFF for a beagley-ai-style no-TIDL wheel)"
        done
    fi

    # --- Clean ---
    rm -rf "$STAGING"
    mkdir -p "$STAGING"

    # --- TVM Python source ---
    echo ">>> Copying TVM Python source ..."
    cp -a "$TVM_HOME/python/tvm" "$STAGING/tvm"
    find "$STAGING/tvm" -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
    find "$STAGING/tvm" -name "*.pyc" -delete 2>/dev/null || true

    # ti_example ships as a whole, but only its tracked content: generated
    # compile outputs (mmalib_only, model-artifacts, tidl, ...) must not
    # leak into the wheel. __init__.py makes it a discoverable package.
    echo ">>> Packaging tvm.ti_example (tracked files only) ..."
    rm -rf "$STAGING/tvm/ti_example"
    mkdir -p "$STAGING/tvm/ti_example"
    (cd "$TVM_HOME" && git ls-files -z python/tvm/ti_example) | \
        while IFS= read -r -d '' f; do
            rel="${f#python/tvm/ti_example/}"
            mkdir -p "$STAGING/tvm/ti_example/$(dirname "$rel")"
            cp -a "$TVM_HOME/$f" "$STAGING/tvm/ti_example/$rel"
        done
    touch "$STAGING/tvm/ti_example/__init__.py"

    # --- Native libraries ---
    echo ">>> Copying native libraries ..."
    # TVM 0.27 splits libtvm.so into libtvm_runtime.so and libtvm_compiler.so.
    # libtvm_runtime_extra.so holds the sort kernels (tvm.contrib.sort.topk
    # etc.) that host-side calibration runs need; the backend autoloader
    # ignores it silently when missing, so it must be bundled.
    # python/tvm/libinfo.py searches <package>/lib/ first for the wheel layout.
    mkdir -p "$STAGING/tvm/lib"
    for lib in libtvm_runtime.so libtvm_runtime_extra.so libtvm_compiler.so; do
        if [ "$STRIP_LIBS" = "1" ]; then
            strip --strip-debug -o "$STAGING/tvm/lib/$lib" "$TVM_LIB_DIR/$lib"
        else
            cp "$TVM_LIB_DIR/$lib" "$STAGING/tvm/lib/"
        fi
    done
    
    # --- Vendored tvm_ffi ---
    # Build the pinned submodule as a wheel and unpack it next to tvm/, so the
    # wheel does not pull a (possibly mismatched) apache-tvm-ffi from PyPI.
    echo ">>> Building and vendoring tvm_ffi from 3rdparty/tvm-ffi ..."
    FFI_WHEEL_DIR="$(mktemp -d)"
    # Build the tvm-ffi wheel with uv (no venv/ensurepip needed)
    command -v uv >/dev/null 2>&1 || { echo "ERROR: uv not found in PATH"; exit 1; }
    FFI_BUILD_LOG="$(mktemp)"
    mkdir -p "$FFI_WHEEL_DIR"
    if ! uv build --wheel --out-dir "$FFI_WHEEL_DIR" \
            "$TVM_HOME/3rdparty/tvm-ffi" > "$FFI_BUILD_LOG" 2>&1; then
        tail -30 "$FFI_BUILD_LOG"
        rm -f "$FFI_BUILD_LOG"
        echo "ERROR: tvm-ffi wheel build failed"; exit 1
    fi
    tail -3 "$FFI_BUILD_LOG"
    rm -f "$FFI_BUILD_LOG"

    FFI_WHEEL="$(ls "$FFI_WHEEL_DIR"/apache_tvm_ffi-*.whl 2>/dev/null | head -1)"
    [ -n "$FFI_WHEEL" ] || { echo "ERROR: tvm-ffi wheel not found"; exit 1; }
    python -m zipfile -e "$FFI_WHEEL" "$FFI_WHEEL_DIR/unpacked"
    cp -a "$FFI_WHEEL_DIR/unpacked/tvm_ffi" "$STAGING/tvm_ffi"
    # Drop the libbacktrace sources (the compiled code is already in libtvm_ffi.so).
    # libtvm_ffi_testing.so stays: tvm_ffi's core extension links against it.
    rm -rf "$STAGING/tvm_ffi/3rdparty"
    FFI_VERSION="$(sed -n 's/^Version: //p' "$FFI_WHEEL_DIR"/unpacked/*.dist-info/METADATA)"
    echo "  tvm_ffi: $FFI_VERSION"
    rm -rf "$FFI_WHEEL_DIR"

    # --- DSP data directory ---
    echo ">>> Staging DSP artifacts ..."
    DATA="$STAGING/tvm/data/ti_dsp"
    mkdir -p "$DATA/firmware" "$DATA/lib" "$DATA/tidl" \
             "$DATA/cmake" "$DATA/dynmod" "$DATA/include/dlpack"
    touch "$STAGING/tvm/data/__init__.py"
    touch "$DATA/__init__.py"

    # DSP runtime libraries
    cp "$DSP_RT/build-c7x-host/libtvm_dsp_runtime_c7x_host.a" "$DATA/lib/"
    cp "$DSP_RT/build-c7x${RUNTIME_SUFFIX}/libtvm_dsp_runtime_c7x.a" "$DATA/lib/"

    # Firmware
    cp "$DSP_RT/firmware/c7x/dsp/build${FW_SUFFIX}/c7x_compute.out" "$DATA/firmware/"
    copy_firmware_manifest "$DATA/firmware/manifest.json"
    cp "$DSP_RT/firmware/c7x/arm/build${RUNTIME_SUFFIX}/c7x_compute" "$DATA/firmware/"
    chmod +x "$DATA/firmware/c7x_compute"
    ARM_SO="$DSP_RT/firmware/c7x/arm/build${RUNTIME_SUFFIX}"
    if [ -f "$ARM_SO/libc7x_arm_runtime.so.1" ]; then
        cp "$ARM_SO/libc7x_arm_runtime.so.1" "$DATA/firmware/libc7x_arm_runtime.so.1"
        cp "$ARM_SO/libc7x_arm_runtime.so.1" "$DATA/firmware/libc7x_arm_runtime.so"
    elif [ -f "$ARM_SO/libc7x_arm_runtime.so" ]; then
        cp "$ARM_SO/libc7x_arm_runtime.so" "$DATA/firmware/libc7x_arm_runtime.so"
    fi

    # The TIDL tools directory came along with python/tvm above. A --tidl
    # OFF wheel (e.g. beagley-ai, which never builds TIDL) must not carry
    # one, even if the source tree has it staged.
    if [ "$TIDL" = "OFF" ]; then
        rm -rf "$DATA/tidl"
        mkdir -p "$DATA/tidl"
    fi

    # Build infrastructure
    cp "$DSP_RT/cmake/toolchain-c7x.cmake" "$DSP_RT/cmake/WeightEmbedding.cmake" "$DATA/cmake/"
    # c7x_host harness (tidl.py _build_c7x_host): dsp-cpp's main, io/ and
    # CMakeLists, plus the two runtime sources it compiles in. It finds the
    # headers and libtvm_dsp_runtime_c7x_host.a through DSP_RUNTIME_DIR.
    DSP_CPP="$TVM_HOME/tests/ti-dsp-runtime/dsp-cpp"
    mkdir -p "$DATA/host/io" "$DATA/dma" "$DATA/mmalib"
    cp "$DSP_CPP/CMakeLists.txt" "$DSP_CPP/main_dsp.cpp" "$DATA/host/"
    cp "$DSP_CPP/io/"*.cpp "$DSP_CPP/io/"*.h "$DATA/host/io/"
    cp "$DSP_RT/dma/tvm_dsp_dma_host.c" "$DATA/dma/"
    # mmalib_wrappers.cpp is compiled into a non-TIDL MMALIB c7x_host build
    # (CMakeLists.txt adds it whenever MMALIB is found and USE_TIDL is off).
    cp "$DSP_RT/mmalib/tidl_maxpool_wrapper.cpp" "$DSP_RT/mmalib/mmalib_wrappers.cpp" "$DATA/mmalib/"
    cp -a "$DSP_RT/dynmod/." "$DATA/dynmod/"
    rm -rf "$DATA/dynmod/build-dynmod" "$DATA/dynmod/build" 2>/dev/null || true
    mkdir -p "$DATA/scripts"
    cp "$DSP_RT/scripts/bin_to_asm.py" "$DATA/scripts/"
    DLPACK="$TVM_HOME/3rdparty/tvm-ffi/3rdparty/dlpack/include/dlpack"
    if [ -d "$DLPACK" ]; then
        cp "$DLPACK"/*.h "$DATA/include/dlpack/"
    fi
    if [ -d "$DSP_RT/include" ]; then
        cp -a "$DSP_RT/include/." "$DATA/include/"
    fi
    # Copy all DSP runtime headers needed by generated lib0.c at compile time.
    # The dynmod CMakeLists adds -I${DSP_RUNTIME_DIR} so every header
    # subdirectory reachable via #include "subdir/header.h" must be present.
    # Firmware internals (dload, compute_service) are excluded — they are only
    # needed to build the firmware binary, not to compile generated code.
    find "$DSP_RT" -name "*.h" \
        ! -path "*/build*" \
        ! -path "*/firmware/c7x/dsp/src/*" \
        ! -path "*/firmware/c7x/arm/*" \
        | while read -r f; do
            rel="${f#$DSP_RT/}"
            mkdir -p "$DATA/$(dirname "$rel")"
            cp "$f" "$DATA/$rel"
        done

    # --- pyproject.toml + version ---
    cp "$SCRIPT_DIR/pyproject.toml" "$STAGING/"
    stamp_pyproject "$STAGING/pyproject.toml"
    # tvm_ffi's compiled extension only loads on the CPython it was built with.
    PY_TAG="cp$(python -c 'import sys; print(f"{sys.version_info[0]}{sys.version_info[1]}")')"
    PY_MM="$(python -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
    sed -i "s/^requires-python = .*/requires-python = \"==${PY_MM}.*\"/" "$STAGING/pyproject.toml"

    # --- Build wheel ---
    PLAT_TAG="linux_$(uname -m)"
    echo ">>> Building wheel (python: $PY_TAG, platform: $PLAT_TAG) ..."
    cd "$STAGING"
    python -m build --wheel --no-isolation \
        -C--build-option=--python-tag="$PY_TAG" \
        -C--build-option=--plat-name="$PLAT_TAG" 2>&1 | tail -5
}

# =====================================================================
# aarch64 inference wheel
# =====================================================================
build_arm64() {
    echo "=== ti_tvm ${BOARD} wheel (aarch64) ==="
    echo "  TVM_HOME:      $TVM_HOME"
    echo "  $BOARD_DDR_DESC"
    echo ""

    # --- Validate ---
    check_file "$DSP_RT/firmware/c7x/dsp/build${FW_SUFFIX}/c7x_compute.out" \
        "Build firmware: cd firmware/c7x/dsp && ./build.sh --board $BOARD --ddr $DDR --tidl $TIDL"
    check_file "$DSP_RT/firmware/c7x/arm/build${RUNTIME_SUFFIX}/c7x_compute" \
        "Build ARM client: cd firmware/c7x/arm && ./build.sh --board $BOARD --ddr $DDR"

    # --- Clean ---
    rm -rf "$STAGING"
    mkdir -p "$STAGING"

    # --- Minimal Python package ---
    echo ">>> Creating minimal tvm package ..."
    mkdir -p "$STAGING/tvm/contrib/c7x"
    mkdir -p "$STAGING/tvm/data/ti_dsp"

    # Stub tvm/__init__.py — does not load libtvm_runtime.so/libtvm_compiler.so
    cat > "$STAGING/tvm/__init__.py" << 'PYEOF'
"""TVM C7x inference runtime (minimal aarch64 package)."""
PYEOF

    # Empty package markers
    touch "$STAGING/tvm/contrib/__init__.py"
    cp "$TVM_HOME/python/tvm/contrib/c7x/__init__.py" "$STAGING/tvm/contrib/c7x/"
    cp "$TVM_HOME/python/tvm/contrib/c7x/c7x_runtime.py" "$STAGING/tvm/contrib/c7x/"
    touch "$STAGING/tvm/data/__init__.py"
    cp "$TVM_HOME/python/tvm/data/ti_dsp/__init__.py" "$STAGING/tvm/data/ti_dsp/"
    cp "$TVM_HOME/python/tvm/data/ti_dsp/paths.py" "$STAGING/tvm/data/ti_dsp/"
    cp "$TVM_HOME/python/tvm/data/ti_dsp/deploy.py" "$STAGING/tvm/data/ti_dsp/"

    # --- Firmware and ARM runtime ---
    echo ">>> Staging firmware artifacts ..."
    DATA="$STAGING/tvm/data/ti_dsp"
    mkdir -p "$DATA/firmware"

    cp "$DSP_RT/firmware/c7x/dsp/build${FW_SUFFIX}/c7x_compute.out" "$DATA/firmware/"
    copy_firmware_manifest "$DATA/firmware/manifest.json"
    cp "$DSP_RT/firmware/c7x/arm/build${RUNTIME_SUFFIX}/c7x_compute" "$DATA/firmware/"
    chmod +x "$DATA/firmware/c7x_compute"

    ARM_SO="$DSP_RT/firmware/c7x/arm/build${RUNTIME_SUFFIX}"
    if [ -f "$ARM_SO/libc7x_arm_runtime.so.1" ]; then
        cp "$ARM_SO/libc7x_arm_runtime.so.1" "$DATA/firmware/libc7x_arm_runtime.so.1"
        cp "$ARM_SO/libc7x_arm_runtime.so.1" "$DATA/firmware/libc7x_arm_runtime.so"
    elif [ -f "$ARM_SO/libc7x_arm_runtime.so" ]; then
        cp "$ARM_SO/libc7x_arm_runtime.so" "$DATA/firmware/libc7x_arm_runtime.so"
    fi

    # Public header for the C++ API (c7x::Module in c7x_runtime.h), plus its
    # only dependency (DLPack), so a C++ consumer can build against the wheel
    # with a single -I flag without checking out the TVM source tree.
    echo ">>> Staging C++ API header ..."
    mkdir -p "$DATA/include/dlpack"
    cp "$DSP_RT/firmware/c7x/arm/include/c7x_runtime.h" "$DATA/include/"
    DLPACK="$TVM_HOME/3rdparty/tvm-ffi/3rdparty/dlpack/include/dlpack"
    if [ -d "$DLPACK" ]; then
        cp "$DLPACK"/*.h "$DATA/include/dlpack/"
    fi

    # --- pyproject.toml + version ---
    cp "$SCRIPT_DIR/pyproject_arm64.toml" "$STAGING/pyproject.toml"
    stamp_pyproject "$STAGING/pyproject.toml"

    # --- Build wheel ---
    echo ">>> Building wheel (platform: linux_aarch64) ..."
    cd "$STAGING"
    python -m build --wheel --no-isolation \
        -C--build-option=--plat-name=linux_aarch64 2>&1 | tail -5
}

# =====================================================================
# beagley-ai inference .deb
# =====================================================================
build_deb() {
    echo "=== tvm-ti-c7x-inference .deb (arm64, beagley-ai) ==="
    echo "  TVM_HOME:      $TVM_HOME"
    echo "  $BOARD_DDR_DESC"
    echo ""

    local FW="$DSP_RT/firmware/c7x/dsp/build${FW_SUFFIX}/c7x_compute.out"
    local ARM="$DSP_RT/firmware/c7x/arm/build${RUNTIME_SUFFIX}"
    check_file "$FW" \
        "Build firmware: cd firmware/c7x/dsp && ./build.sh --board $BOARD --ddr $DDR --tidl $TIDL"
    check_file "$ARM/c7x_compute" \
        "Build ARM client: cd firmware/c7x/arm && ./build.sh --board $BOARD --ddr $DDR"
    check_file "$ARM/libc7x_arm_runtime.so.1" \
        "Build ARM client: cd firmware/c7x/arm && ./build.sh --board $BOARD --ddr $DDR"

    rm -rf "$STAGING"
    local ROOT="$STAGING/root"
    local PY="$ROOT/usr/lib/python3/dist-packages"
    mkdir -p "$ROOT/DEBIAN" "$ROOT/usr/lib/firmware" "$ROOT/usr/bin" \
        "$ROOT/usr/lib/aarch64-linux-gnu" "$ROOT/usr/include/c7x/dlpack" \
        "$PY/tvm/contrib/c7x" "$PY/tvm/data/ti_dsp" "$STAGING/dist"

    # Same names and modes deploy.py and arm/build.sh deploy have always
    # used, at the Debian paths. /lib is /usr/lib on the board.
    install -m 0644 "$FW" "$ROOT/usr/lib/firmware/j722s-c71_0-fw"
    install -m 0755 "$ARM/c7x_compute" "$ROOT/usr/bin/c7x_compute"
    install -m 0644 "$ARM/libc7x_arm_runtime.so.1" \
        "$ROOT/usr/lib/aarch64-linux-gnu/libc7x_arm_runtime.so.1"
    ln -s libc7x_arm_runtime.so.1 "$ROOT/usr/lib/aarch64-linux-gnu/libc7x_arm_runtime.so"

    install -m 0644 "$DSP_RT/firmware/c7x/arm/include/c7x_runtime.h" "$ROOT/usr/include/c7x/"
    local DLPACK="$TVM_HOME/3rdparty/tvm-ffi/3rdparty/dlpack/include/dlpack"
    if [ -d "$DLPACK" ]; then
        install -m 0644 "$DLPACK"/*.h "$ROOT/usr/include/c7x/dlpack/"
    fi

    # The same minimal Python package as the arm64 wheel, minus deploy.py:
    # the package itself puts the firmware, CLI and library in place.
    # Stub tvm/__init__.py -- does not load libtvm_runtime.so/libtvm_compiler.so
    echo '"""TVM C7x inference runtime (minimal aarch64 package)."""' > "$PY/tvm/__init__.py"
    touch "$PY/tvm/contrib/__init__.py" "$PY/tvm/data/__init__.py"
    install -m 0644 "$TVM_HOME/python/tvm/contrib/c7x/__init__.py" \
        "$TVM_HOME/python/tvm/contrib/c7x/c7x_runtime.py" "$PY/tvm/contrib/c7x/"
    install -m 0644 "$TVM_HOME/python/tvm/data/ti_dsp/__init__.py" \
        "$TVM_HOME/python/tvm/data/ti_dsp/paths.py" "$PY/tvm/data/ti_dsp/"

    # Package modes must not depend on the builder's umask.
    find "$ROOT" -type d -exec chmod 0755 {} +
    chmod 0644 "$PY/tvm/__init__.py" "$PY/tvm/contrib/__init__.py" "$PY/tvm/data/__init__.py"

    # Debian revision 1: the first packaging of this upstream version. dpkg
    # orders 0.27.0 before 0.27.0-1, so dropping the revision would make apt
    # see every new package as a downgrade of one built with it.
    local VERSION
    VERSION="$(get_version)-1"
    sed "s/@VERSION@/${VERSION}/" "$SCRIPT_DIR/deb/control.in" > "$ROOT/DEBIAN/control"
    install -m 0755 "$SCRIPT_DIR/deb/preinst" "$SCRIPT_DIR/deb/postinst" \
        "$SCRIPT_DIR/deb/postrm" "$ROOT/DEBIAN/"
    echo "  Version: $VERSION"

    echo ">>> Building .deb ..."
    dpkg-deb --root-owner-group --build "$ROOT" \
        "$STAGING/dist/tvm-ti-c7x-inference_${VERSION}_arm64.deb"
}

# =====================================================================
# Main
# =====================================================================
case "$TARGET" in
    x86)   build_x86 ;;
    arm64) build_arm64 ;;
    deb)   build_deb ;;
esac

echo ""
if [ "$TARGET" = "deb" ]; then
    echo "=== Package built ==="
    ls -lh "$STAGING/dist/"*.deb
else
    echo "=== Wheel built ==="
    ls -lh "$STAGING/dist/"*.whl
fi
