#!/usr/bin/env bash
# Python venv + test dependency setup for the TI DSP test suite, used by the
# docker-based validate flow (src/runtime/ti_dsp/validate_all.sh). The native
# Jenkins job's "Python Setup" stage runs build_tvm.sh --setup-venv instead.
# Both install tests/ti-dsp-runtime/requirements/, so the two get the exact
# same pinned versions -- this project has already been bitten once by numpy
# version drift between two separately-maintained install paths.
#
# Meant to be `source`d (it needs to leave VIRTUAL_ENV/PATH set in the
# calling shell for a subsequent pytest invocation), but running it
# directly also leaves a usable venv on disk.
#
# Assumes cwd is the repo root -- same assumption build_all.sh and the
# Jenkinsfile's own sh steps make (docker/bash.sh sets --workdir to the
# repo mount point, so this holds whether invoked directly or via
# `docker/bash.sh <image> -- bash tests/ti-dsp-runtime/setup_test_env.sh`).
#
# Usage:
#   source tests/ti-dsp-runtime/setup_test_env.sh
#   VENV_DIR=.venv-ci-c7x source tests/ti-dsp-runtime/setup_test_env.sh
#
# VENV_DIR defaults to .venv -- the same path the Jenkinsfile's Python Setup
# stage uses. The docker validate flow overrides it to .venv-ci-c7x: the
# repo is bind-mounted (not copied) into the container, so a literal .venv
# at the repo root would be the same path a developer's own local dev venv
# lives at, and running this against a personal checkout would reuse or
# clobber it with these CI-pinned versions.
#
# TORCH_HOME defaults to $HOME/.cache/torch, matching the Jenkinsfile's own
# default -- but $HOME inside a docker/bash.sh container is the repo mount
# point, not the host user's real home, so a containerized caller (e.g.
# validate_all.sh) must either export TORCH_HOME itself before sourcing
# this, or bind-mount the host's real torch cache to $HOME/.cache/torch.

set -euo pipefail

VENV_DIR="${VENV_DIR:-.venv}"
TORCH_HOME="${TORCH_HOME:-$HOME/.cache/torch}"

if [ ! -d "${TORCH_HOME}/hub/checkpoints" ]; then
    echo "ERROR: Torchvision model cache not found at ${TORCH_HOME}/hub/checkpoints" >&2
    echo "" >&2
    echo "DSP tests require pre-cached pretrained model weights because this" >&2
    echo "machine cannot download them from download.pytorch.org." >&2
    echo "" >&2
    echo "Fix: on a machine with internet access, run:" >&2
    echo "  python -c \"from torchvision import models; [getattr(models, m)(weights='DEFAULT') for m in ['squeezenet1_1','shufflenet_v2_x1_0','mobilenet_v2','mobilenet_v3_small','mobilenet_v3_large','efficientnet_b0','densenet121','resnet34','resnet18']]\"" >&2
    echo "  scp -r ~/.cache/torch <user>@<host>:${TORCH_HOME}" >&2
    return 1 2>/dev/null || exit 1
fi

test -d "${VENV_DIR}" || uv venv "${VENV_DIR}"
export VIRTUAL_ENV="$(cd "${VENV_DIR}" && pwd)"
export PATH="${VIRTUAL_ENV}/bin:${PATH}"

# The pins and why each is pinned are in tests/ti-dsp-runtime/requirements/.
# build_tvm.sh --setup-venv installs the same files in the same order, which
# matters (see requirements/README.md).
REQ_DIR="tests/ti-dsp-runtime/requirements"
uv pip install -r "${REQ_DIR}/base.txt"
uv pip install -r "${REQ_DIR}/torch.txt"
uv pip install -r "${REQ_DIR}/models.txt"
# 3rdparty/tvm-ffi carries a local device-mapping patch (adds
# c_static_lib -> kDLCPU in device.pxi). build_all.sh applies it via
# patches/apply.sh, but this script is also run standalone, so apply it
# here too before the Cython extension is compiled -- otherwise
# tvm.device("c_static_lib") fails at runtime with "Unknown device".
bash patches/apply.sh
uv pip install -e 3rdparty/tvm-ffi
