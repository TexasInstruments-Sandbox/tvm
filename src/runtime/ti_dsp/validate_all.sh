#!/bin/bash
# Deploy + hardware-validate the C7x DSP stack for one target board --
# firmware/ARM-client deploy, board health check with recovery, and the
# quantized-model test suite on real c7x_dload hardware.
#
# Meant to be handed to `docker/bash.sh <ci-image> -- bash
# src/runtime/ti_dsp/validate_all.sh ...` so it runs against the
# bind-mounted repo inside the ci_c7x container, pairing with
# build_all.sh -- but nothing here is docker-specific, it runs the same way
# directly on a host with the TI toolchain/SDKs already on PATH/env,
# matching this project's own Build instructions. Assumes build_all.sh
# --board <same board> --wheels already ran against this same checkout:
# this script only deploys and tests, it doesn't build. Tests run against
# the packaged ti_tvm (x86) wheel (the artifact actually shipped to
# users), installed from packaging/ti_dsp/staging-x86/dist/ -- not the
# source tree via PYTHONPATH.
#
# Usage:
#   src/runtime/ti_dsp/validate_all.sh --board <j722s|beagley-ai>
#       [--ddr <4gb|8gb>] [--skip-deploy]
#       [--x86-wheel <path>] [--deb <path>] [--only <env|board>]
#
# --skip-deploy assumes the board already has the firmware/ARM client this
# checkout just built (e.g. a prior invocation already deployed it) -- the
# board health check and quantized test run still happen.
#
# --only runs one part and exits: "env" sets up the test venv and installs
# the x86 wheel (step 1); "board" deploys and health-checks the board (steps
# 2-3). Jenkinsfile.docker uses them to run the pytest suites as separate
# stages against that venv and board.
#
# --x86-wheel and --deb (beagley-ai's board package) each accept either an
# exact file or a directory to glob (same discovery rule as the default
# packaging/ti_dsp/staging-{x86,deb}/dist/ lookup) -- this is
# what lets packages built elsewhere (e.g. a c7x-build-wheels.yml GitHub
# Actions artifact) be validated against real hardware without a local
# build_all.sh run first.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TVM_HOME="$(cd "$SCRIPT_DIR/../../.." && pwd)"
source "$SCRIPT_DIR/board_build_dir.sh"

TVM_BOARD=""
TVM_DDR=""
SKIP_DEPLOY=0
X86_WHEEL_OVERRIDE=""
DEB_OVERRIDE=""
ONLY=""

while [ $# -gt 0 ]; do
    case "$1" in
        --board) TVM_BOARD="$2"; shift 2 ;;
        --board=*) TVM_BOARD="${1#*=}"; shift ;;
        --ddr) TVM_DDR="$2"; shift 2 ;;
        --ddr=*) TVM_DDR="${1#*=}"; shift ;;
        --skip-deploy) SKIP_DEPLOY=1; shift ;;
        --x86-wheel) X86_WHEEL_OVERRIDE="$2"; shift 2 ;;
        --x86-wheel=*) X86_WHEEL_OVERRIDE="${1#*=}"; shift ;;
        --deb) DEB_OVERRIDE="$2"; shift 2 ;;
        --deb=*) DEB_OVERRIDE="${1#*=}"; shift ;;
        --only) ONLY="$2"; shift 2 ;;
        --only=*) ONLY="${1#*=}"; shift ;;
        -h|--help) sed -n '2,37p' "$0"; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

if [ -z "$TVM_BOARD" ]; then
    echo "Error: --board <j722s|beagley-ai> is required" >&2
    exit 1
fi
case "$ONLY" in
    ""|env|board) ;;
    *) echo "Error: --only must be env or board (got: $ONLY)" >&2; exit 1 ;;
esac
if [ "$TVM_BOARD" = "am62d" ]; then
    # Wheel-based deploy + quantized MMALIB tests; none of that exists for
    # am62d yet.  Without this it would silently take the j722s/am67a path.
    echo "Error: validate_all.sh does not support --board am62d yet" >&2
    exit 1
fi

case "$TVM_BOARD" in
    beagley-ai) BOARD_TARGET_HOST="beagley-ai" ;;
    *)          BOARD_TARGET_HOST="am67a" ;;
esac

# Firmware output dir -- mirrors build_all.sh's own --wheels-branch
# derivation of FW_SUFFIX, so this can never drift from what actually got
# built (beagley-ai always builds --tidl OFF --mmalib ON; see build_all.sh).
[ "$TVM_BOARD" = "beagley-ai" ] && { TVM_TIDL=OFF; TVM_MMALIB=ON; }
resolve_board_build_dir
FW_SUFFIX="$BUILD_SUFFIX"

# Resolves to a single wheel path: an explicit override (either an exact
# .whl file or a directory to glob) if given, else $default_dir. Picking
# the newest match (`ls -t | head -1`) handles both the normal case
# (exactly one wheel, since build_wheel.sh clears its staging dir before
# each build) and a stale leftover from an interrupted/manually-copied
# prior build.
resolve_wheel() {
    local override="$1" glob_pattern="$2" default_dir="$3" label="$4"
    local dir="${override:-$default_dir}"
    if [ -n "$override" ] && [ -f "$override" ]; then
        echo "$override"
        return 0
    fi
    shopt -s nullglob
    local matches=("$dir"/$glob_pattern)
    shopt -u nullglob
    if [ "${#matches[@]}" -eq 0 ]; then
        echo "ERROR: no $label package found under $dir" >&2
        echo "  Build it first: bash src/runtime/ti_dsp/build_all.sh --board $TVM_BOARD --wheels" >&2
        echo "  Or pass an explicit --$label <file-or-dir>" >&2
        exit 1
    fi
    ls -t "${matches[@]}" | head -1
}

cd "$TVM_HOME"
if [ "$ONLY" != "board" ]; then
echo "=== [1/5] Python test environment ==="
# $HOME inside a docker/bash.sh container is the repo mount point, not the
# host's real home -- default TORCH_HOME to a repo-relative path so a
# containerized caller just needs to bind-mount the host's real torch
# cache to that path rather than fight $HOME semantics.
export TORCH_HOME="${TORCH_HOME:-$TVM_HOME/.cache/torch}"
export VENV_DIR=.venv-ci-c7x
source tests/ti-dsp-runtime/setup_test_env.sh

# Install the packaged wheel -- the artifact actually shipped to users --
# rather than pointing PYTHONPATH at the source tree, so this validates
# what ships, not just what's on disk in this checkout. Same wheel and
# same --force-reinstall --no-deps flags as tests/ti-dsp-runtime/Jenkinsfile's
# own "Build & Install Wheels" stage.
X86_WHEEL="$(resolve_wheel "$X86_WHEEL_OVERRIDE" "ti_tvm-*x86_64.whl" \
    "$TVM_HOME/packaging/ti_dsp/staging-x86/dist" "x86-wheel")"
uv pip install --force-reinstall --no-deps "$X86_WHEEL"

# docker/bash.sh injects PYTHONPATH=<repo>/python into any *ci*-named
# image (see "Set TVM import path inside the docker image" there), which
# takes precedence over the venv's site-packages and silently shadows the
# wheel just installed above with the source tree. Clear it so `import
# tvm` actually resolves to the wheel.
unset PYTHONPATH
[ "$ONLY" = "env" ] && exit 0
fi

# BatchMode: key auth only. Without it, a key the board doesn't accept falls
# back to password prompts that CI can't answer, and wait_for_ssh reads the
# failure as a board still rebooting.
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=no)

wait_for_ssh() {
    local tries=12 err
    for i in $(seq 1 "$tries"); do
        err="$(ssh "${SSH_OPTS[@]}" -o ConnectTimeout=5 "root@${BOARD_TARGET_HOST}" true 2>&1)" \
            && return 0
        if [[ "$err" == *"Permission denied"* ]]; then
            echo "ERROR: root@${BOARD_TARGET_HOST} rejected this user's SSH key:" >&2
            echo "  $err" >&2
            echo "  Add its public key to /root/.ssh/authorized_keys on the board." >&2
            exit 1
        fi
        echo "Waiting for ${BOARD_TARGET_HOST} to come back up... ($i/$tries)"
        sleep 10
    done
    ssh "${SSH_OPTS[@]}" "root@${BOARD_TARGET_HOST}" true
}

reboot_and_wait() {
    # Check access first: reboot's "|| true" would otherwise hide a rejected key.
    wait_for_ssh
    ssh "${SSH_OPTS[@]}" "root@${BOARD_TARGET_HOST}" reboot || true
    sleep 30
    wait_for_ssh
}

if [ "$SKIP_DEPLOY" -eq 0 ]; then
    echo "=== [2/5] Deploy firmware + ARM client (board=$TVM_BOARD) ==="
    reboot_and_wait
    if [ "$TVM_BOARD" = "beagley-ai" ]; then
        # BeagleY-AI installs the board runtime .deb: apt puts the firmware,
        # CLI, runtime library, header and Python module at the standard
        # /usr paths and pulls python3-numpy if it is missing. --deb can
        # point at a GitHub-Actions-built package instead of a local build.
        DEB="$(resolve_wheel "$DEB_OVERRIDE" "tvm-ti-c7x-inference_*_arm64.deb" \
            "$TVM_HOME/packaging/ti_dsp/staging-deb/dist" "deb")"
        REMOTE_DEB="/tmp/$(basename "$DEB")"
        scp "${SSH_OPTS[@]}" "$DEB" "root@${BOARD_TARGET_HOST}:${REMOTE_DEB}"
        # --reinstall: a rebuilt package with an unchanged version still
        # replaces the old files.
        ssh "${SSH_OPTS[@]}" "root@${BOARD_TARGET_HOST}" \
            bash -s -- "$REMOTE_DEB" "${http_proxy:-}" "${https_proxy:-}" <<'REMOTE_EOF'
set -e
remote_deb="$1"
export http_proxy="$2" https_proxy="$3" DEBIAN_FRONTEND=noninteractive
if ! apt-get install -y -qq --reinstall "$remote_deb"; then
    apt-get update -qq
    apt-get install -y -qq --reinstall "$remote_deb"
fi
rm -f "$remote_deb"
REMOTE_EOF
    else
        ( cd "$TVM_HOME/src/runtime/ti_dsp/firmware/c7x" && \
          ./deploy-c7x.sh --board "$TVM_BOARD" "dsp/build${FW_SUFFIX}/c7x_compute.out" )
        ( cd "$TVM_HOME/src/runtime/ti_dsp/firmware/c7x/arm" && \
          ./build.sh --board "$TVM_BOARD" deploy )
    fi
    # Reboot so remoteproc autostart loads the newly-copied firmware --
    # copying while the board is running avoids the EBUSY error from
    # stopping remoteproc mid-vdev-negotiation (see deploy-c7x.sh).
    reboot_and_wait
else
    echo "=== [2/5] Deploy firmware + ARM client -- skipped (--skip-deploy) ==="
fi

echo "=== [3/5] Board health check ==="
# c7x_compute by name, with /usr/local/bin (where the j722s scp deploy puts
# it) added: the Arago image leaves it off the non-interactive ssh PATH.
BOARD_CLI='export PATH="$PATH:/usr/local/bin"; c7x_compute'
if ! ssh "${SSH_OPTS[@]}" \
        "root@${BOARD_TARGET_HOST}" "$BOARD_CLI status"; then
    echo "Board unresponsive -- attempting stop/start recovery"
    ( cd "$TVM_HOME/src/runtime/ti_dsp/firmware/c7x" && ./deploy-c7x.sh --board "$TVM_BOARD" --stop ) || true
    sleep 3
    ( cd "$TVM_HOME/src/runtime/ti_dsp/firmware/c7x" && ./deploy-c7x.sh --board "$TVM_BOARD" --start )
    sleep 3
    if ! ssh "${SSH_OPTS[@]}" \
            "root@${BOARD_TARGET_HOST}" "$BOARD_CLI status"; then
        echo "Stop/start failed -- rebooting board"
        reboot_and_wait
        ssh "${SSH_OPTS[@]}" \
            "root@${BOARD_TARGET_HOST}" "$BOARD_CLI status"
    fi
fi

[ "$ONLY" = "board" ] && exit 0

echo "=== [4/5] Quantized MMALIB model tests (board=$TVM_BOARD) ==="
# Deliberately MMALIB-only, not both suites -- the plain (non-MMALIB)
# c_static_lib path is exercised by the native Jenkinsfile's own nightly run
# instead; this Docker-based flow's job is validating the shipped wheel +
# MMALIB offload against real hardware, not full test-suite duplication.
mkdir -p "$TVM_HOME/results"
( cd "$TVM_HOME/tests/ti-dsp-runtime" && \
  pytest -p no:tvm.testing.plugin --rootdir=. quantized/ \
      --dsp-mode=c7x_dload \
      --board "$TVM_BOARD" \
      --mmalib \
      --isolate \
      -v \
      --junit-xml="$TVM_HOME/results/quantized_mmalib_dload.xml" )

echo "=== [5/5] Standalone example smoke tests (board=$TVM_BOARD) ==="
# tests/ti-dsp-runtime/examples/ -- hand-run demos of the public offload
# APIs (Python C7xVirtualMachine, C++ c7x::Module) that aren't otherwise
# covered by any pytest suite. Reuses the firmware/ARM client this script
# already deployed above. Full defaults (no --image): YOLO26 runs all 3
# bundled test images, ResNet-18 its 1 default image.
( cd "$TVM_HOME/tests/ti-dsp-runtime" && \
  python examples/run_yolo26_detection.py \
      --board "$TVM_BOARD" \
      2>&1 | tee "$TVM_HOME/results/example_yolo26.log" )
( cd "$TVM_HOME/tests/ti-dsp-runtime" && \
  python examples/run_resnet18_classification.py \
      --board "$TVM_BOARD" \
      2>&1 | tee "$TVM_HOME/results/example_resnet18.log" )
