#!/bin/bash
#
# Build script for C7x Compute Service - ARM Client
#
# Usage:
#   ./build.sh          - Cross-compile for ARM64 (default)
#   ./build.sh native   - Native compile (run on target)
#   ./build.sh clean    - Clean build directory
#   ./build.sh deploy   - Deploy to target
#
#   --board <j722s-evm|beagley-ai|am62d> - Target board (required)
#   --ddr <4gb|8gb>                     - Shared-DMA DDR size (default: per-board)
#   --host <[user@]name|ip>             - Deploy host, overriding the --board default
#
# --board/--ddr affect the cosmetic C7X_SHARED_PHYS_BASE sanity check in
# c7x_compute_client.cpp (see cmake/boards.cmake), build-dir naming, and
# (for `deploy`) which host's hostname default is used.
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ARM64 cross-compiler (Ubuntu packages: gcc-aarch64-linux-gnu, g++-aarch64-linux-gnu)
CROSS_COMPILE="${CROSS_COMPILE:-aarch64-linux-gnu-}"

SUBCOMMAND=""
TVM_BOARD=""
TVM_DDR=""
TVM_HOST=""
while [ $# -gt 0 ]; do
    case "$1" in
        --board) TVM_BOARD="$2"; shift 2 ;;
        --board=*) TVM_BOARD="${1#*=}"; shift ;;
        --ddr) TVM_DDR="$2"; shift 2 ;;
        --ddr=*) TVM_DDR="${1#*=}"; shift ;;
        --host) TVM_HOST="$2"; shift 2 ;;
        --host=*) TVM_HOST="${1#*=}"; shift ;;
        *) SUBCOMMAND="$1"; shift ;;
    esac
done

NPROC=$(nproc 2>/dev/null || echo 8)

if [ -z "$TVM_BOARD" ]; then
    echo "Error: --board <j722s-evm|beagley-ai|am62d> is required" >&2
    exit 1
fi

# Deploy host is a deterministic function of --board (am67a is j722s-evm's
# hostname, not a distinct board); use an SSH-config alias if your board is
# reachable under a different name.
case "$TVM_BOARD" in
    beagley-ai) TARGET_HOST="beagley-ai" ;;
    am62d)      TARGET_HOST="am62d" ;;
    *)          TARGET_HOST="am67a" ;;
esac
[ -n "$TVM_HOST" ] && TARGET_HOST="$TVM_HOST"

# Board/ddr -> build-dir suffix. Shared with build_runtime.sh and
# firmware/c7x/dsp/build.sh so all three always agree on where a given
# board's artifacts live; cmake/boards.cmake remains the sole source of
# truth for what actually gets built.
source "${SCRIPT_DIR}/../../../board_build_dir.sh"
resolve_board_build_dir
BUILD_DIR="${SCRIPT_DIR}/build${BUILD_SUFFIX}"

# Plain string, not an array: values are always simple enum tokens (no
# spaces), and an empty array expanded under `set -u` is an unbound-variable
# error on bash < 4.4.
CMAKE_BOARD_ARGS=""
[ -n "$TVM_BOARD" ] && CMAKE_BOARD_ARGS="$CMAKE_BOARD_ARGS -DTVM_BOARD=$TVM_BOARD"
[ -n "$TVM_DDR" ] && CMAKE_BOARD_ARGS="$CMAKE_BOARD_ARGS -DTVM_DDR=$TVM_DDR"

case "$SUBCOMMAND" in
    clean)
        echo "Cleaning build directory..."
        rm -rf "${BUILD_DIR}"
        echo "Done."
        ;;
    native)
        echo "Building natively (must run on ARM64 target)..."
        mkdir -p "${BUILD_DIR}"
        cd "${BUILD_DIR}"
        cmake $CMAKE_BOARD_ARGS ..
        make ${VERBOSE:+VERBOSE=1} -j${NPROC}
        echo ""
        echo "Build complete:"
        echo "  ${BUILD_DIR}/c7x_compute"
        echo "  ${BUILD_DIR}/libc7x_arm_runtime.so"
        if [ -f "${BUILD_DIR}/test_c7x_runtime" ]; then
            echo "  ${BUILD_DIR}/test_c7x_runtime"
        fi
        ;;
    deploy)
        if [ ! -f "${BUILD_DIR}/c7x_compute" ] || [ ! -f "${BUILD_DIR}/libc7x_arm_runtime.so" ]; then
            echo "Error: Build artifacts not found. Run './build.sh' first."
            exit 1
        fi
        echo "Deploying to ${TARGET_HOST}..."
        scp "${BUILD_DIR}/c7x_compute" "${TARGET_HOST}:/usr/local/bin/"
        # Remove both library names first: scp follows an existing symlink,
        # so a board where .so links to .so.1 would get the library written
        # into .so.1, and the ln -sf below would then fail with "are the
        # same file".
        ssh "${TARGET_HOST}" \
            "rm -f /usr/local/lib/libc7x_arm_runtime.so \
                   /usr/local/lib/libc7x_arm_runtime.so.1"
        scp "${BUILD_DIR}/libc7x_arm_runtime.so" "${TARGET_HOST}:/usr/local/lib/"
        # c7x_runtime.h is intentionally not deployed to /usr/local/include —
        # C++ consumers resolve it from the ti_tvm (aarch64) wheel
        # (tvm.data.ti_dsp.paths.find_c7x_include_dir()) or the source tree
        # instead. See python/tvm/contrib/c7x/README.md.
        # Deploy test binary if it was built
        if [ -f "${BUILD_DIR}/test_c7x_runtime" ]; then
            scp "${BUILD_DIR}/test_c7x_runtime" "${TARGET_HOST}:/usr/local/bin/"
            echo "Deployed test_c7x_runtime"
        fi
        # Ensure /usr/local/lib is in the dynamic linker search path and create
        # the SONAME symlink (.so.1) that the binary's DT_NEEDED entry requires.
        ssh "${TARGET_HOST}" \
            "mkdir -p /etc/ld.so.conf.d && \
             echo /usr/local/lib > /etc/ld.so.conf.d/c7x_arm_runtime.conf && \
             ln -sf /usr/local/lib/libc7x_arm_runtime.so \
                    /usr/local/lib/libc7x_arm_runtime.so.1 && \
             ldconfig"
        # ldconfig repoints .so.1 at whichever file in /usr/local/lib carries
        # the libc7x_arm_runtime.so.1 SONAME, so a stray old copy there (e.g.
        # libc7x_arm_runtime.so.1.bak) silently wins over the library just
        # deployed, and c7x_compute then reports a protocol mismatch with
        # the firmware. Fail here instead.
        LINK_TARGET=$(ssh "${TARGET_HOST}" \
            "readlink -f /usr/local/lib/libc7x_arm_runtime.so.1")
        if [ "${LINK_TARGET}" != "/usr/local/lib/libc7x_arm_runtime.so" ]; then
            echo "Error: libc7x_arm_runtime.so.1 resolves to ${LINK_TARGET}," >&2
            echo "  not the deployed /usr/local/lib/libc7x_arm_runtime.so." >&2
            echo "  Remove the other copy with that SONAME from /usr/local/lib" >&2
            echo "  on ${TARGET_HOST} and deploy again." >&2
            exit 1
        fi
        echo "Deployed to ${TARGET_HOST}:"
        echo "  /usr/local/bin/c7x_compute"
        echo "  /usr/local/lib/libc7x_arm_runtime.so"
        ;;
    *)
        echo "Cross-compiling for ARM64 (board=$BOARD ddr=$DDR)..."
        mkdir -p "${BUILD_DIR}"
        cd "${BUILD_DIR}"
        cmake -DCMAKE_CXX_COMPILER="${CROSS_COMPILE}g++" \
              $CMAKE_BOARD_ARGS \
              ..
        make ${VERBOSE:+VERBOSE=1}
        echo ""
        echo "Build complete:"
        echo "  ${BUILD_DIR}/c7x_compute"
        echo "  ${BUILD_DIR}/libc7x_arm_runtime.so"
        if [ -f "${BUILD_DIR}/test_c7x_runtime" ]; then
            echo "  ${BUILD_DIR}/test_c7x_runtime"
        fi
        echo ""
        echo "Next steps:"
        echo "  ./build.sh deploy  - Deploy to target (${TARGET_HOST})"
        echo ""
        echo "Or copy manually:"
        echo "  scp ${BUILD_DIR}/c7x_compute ${TARGET_HOST}:/usr/local/bin/"
        echo "  scp ${BUILD_DIR}/libc7x_arm_runtime.so ${TARGET_HOST}:/usr/local/lib/"
        echo "  ssh ${TARGET_HOST} ldconfig"
        ;;
esac
