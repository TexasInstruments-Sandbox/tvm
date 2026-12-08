# Building and Validating with Docker

`docker/Dockerfile.ci_c7x` builds an image with every tool a BeagleY-AI build
needs, so nothing but Docker is installed on the host. With it,
`build_all.sh` builds everything for the board and `validate_all.sh` deploys
it and runs the examples and the hardware tests. This is the path CI uses, and
the shortest way from a clean checkout to a validated board. For day-to-day
work on any board, see [Building with `build_tvm.sh`](build-script.md)
instead.

## Overview

Getting a model running on a real BeagleY-AI board is five steps, but
only three commands -- `validate_all.sh` bundles the deploy, the two
runnable examples, and an optional hardware test suite into one
invocation:

```mermaid
flowchart TD
    A(["1: docker build<br/>build the ci_c7x image"]) --> B["2: build_all.sh --wheels<br/>compile TVM + DSP runtime + firmware;<br/>package the x86 compile wheel +<br/>board runtime .deb"]
    B --> C["3: validate_all.sh<br/>install the x86 wheel on the host,<br/>apt install the .deb<br/>on the board, reboot"]
    C --> D["4: run the 2 examples<br/>YOLO26 detection, ResNet-18 classification"]
    C -. optional .-> E(["5: quantized MMALIB test suite"])
```

1. **Build the image** -- `docker build ... -f docker/Dockerfile.ci_c7x`
   bakes in the TI CGT C7000 compiler, PSDK RTOS, and the aarch64
   cross-compiler, so none of that needs installing on the host.
2. **Build the packages** -- `build_all.sh --board beagley-ai --wheels`
   compiles TVM core, the DSP runtime, firmware, and the ARM client,
   then packages the `ti_tvm` wheel (x86, compiles and
   quantizes models on the dev host) and the `tvm-ti-c7x-inference`
   Debian package (arm64, installed on the board).
3. **Deploy** -- `validate_all.sh --board beagley-ai` installs the x86
   wheel into the host/container venv, then copies the `.deb` to the
   board and installs it with `apt-get install`, which puts the
   firmware image, the `c7x_compute` CLI, the runtime library, the C++
   header and the Python API at the standard system paths, and
   reboots so remoteproc autostart picks up the new firmware.
4. **Run the 2 examples** -- the same `validate_all.sh` invocation then
   runs `run_yolo26_detection.py` and `run_resnet18_classification.py`
   end to end (quantize, compile, deploy, infer) against the board.
5. **Optional: quantized MMALIB test suite** -- `validate_all.sh` also
   runs the quantized MMALIB pytest suite against real hardware; this
   is supplementary regression coverage, not required to get a model
   running. It compiles and runs 79 quantized model tests, which take
   about three hours on BeagleY-AI; to only deploy, see
   [Deploying without the test run](beagley-ai-setup.md#deploying-without-the-test-run).

Steps 3-5 need a board set up once beforehand: flashed with the official
Armbian image, reachable as `root@beagley-ai`, with the vision-apps memory
map enabled. See [Setting Up the BeagleY-AI Board](beagley-ai-setup.md).

`validate_all.sh` takes `--x86-wheel <path>` and `--deb <path>`; each
accepts an exact file or a directory to search. So packages you didn't
build locally, such as the `c7x-build-wheels.yml` GitHub Actions nightly
artifacts, can be deployed and validated on real hardware without running
`build_all.sh` first. To install the
board package by hand instead, see [Deploying without the test
run](beagley-ai-setup.md#deploying-without-the-test-run).

## Building and validating

`docker/Dockerfile.ci_c7x` bakes in everything needed to build for
BeagleY-AI -- the TI CGT C7000 compiler, TI SysConfig, PSDK RTOS, LLVM,
the aarch64 cross-compiler, and `uv` -- so none of that needs installing
on the host directly. Start from a fresh clone, including submodules:

```bash
git clone https://github.com/TexasInstruments-Sandbox/tvm
cd tvm
git submodule update --init --recursive
```

This is the fastest path from a clean checkout to a validated board;
three commands:

```bash
# 1. Build the image. --build-arg BASE_IMAGE=ubuntu:24.04 is required.
#    Behind a corporate proxy, also pass http_proxy/https_proxy as
#    shown; otherwise drop those two lines.
docker build -t tvm.ci_c7x:latest \
  --build-arg BASE_IMAGE=ubuntu:24.04 \
  --build-arg http_proxy=$http_proxy \
  --build-arg https_proxy=$https_proxy \
  -f docker/Dockerfile.ci_c7x docker/

# 2. Build TVM + DSP runtime + firmware + ARM client + packaging
#    wheels for BeagleY-AI
docker/bash.sh tvm.ci_c7x -- \
    bash src/runtime/ti_dsp/build_all.sh --board beagley-ai --wheels

# 3. Deploy firmware and hardware-validate on a BeagleY-AI board,
#    installing and testing the wheel from step 2 (not this checkout).
#    Needs SSH access to the board and cached torchvision weights; see
#    docker/README_c7x.md for mount/proxy details.
docker/bash.sh --net=host \
    -v ~/.ssh:$(pwd)/.ssh:ro \
    -v ~/.cache/torch:$(pwd)/.cache/torch:ro \
    --env http_proxy=$http_proxy --env https_proxy=$https_proxy \
    tvm.ci_c7x -- \
    bash src/runtime/ti_dsp/validate_all.sh --board beagley-ai
```

`docker/bash.sh` bind-mounts this repo into the container and runs as
your host user, so all output -- builds, wheels, the `.venv-ci-c7x` test
venv -- lands in this same working tree, owned by you; nothing is
copied into or built inside the image itself. The image supports
BeagleY-AI only.

See `docker/README_c7x.md` in the source tree for the SSH/torch cache
mount details, why `PYTHONPATH` gets explicitly unset before testing,
and how this wires into Jenkins.

When the run finishes, see [Confirming the board is
alive](getting-started.md#confirming-the-board-is-alive) to check the board by
hand, and [Compile and run a model](getting-started.md#compile-and-run-a-model)
to compile your own.
