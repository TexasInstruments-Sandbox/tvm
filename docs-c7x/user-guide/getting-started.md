# Getting Started

There are two ways to build and run, and they share the same wheels,
firmware and compiler:

| Path                                                                                                   | Use it for                                                                            | Boards                                                                                       |
| ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| [`build_tvm.sh` + `compile_model`](#build-with-build_tvmsh)                                         | Day-to-day development: build one board's pieces, compile your own ONNX model, run it | `j722s`, `beagley-ai`, `am62d`                                                         |
| [Docker + `build_all.sh` + `validate_all.sh`](#docker-recommended-self-contained-build-environment) | CI and hardware validation of a clean checkout                                        | `beagley-ai` (Docker image); `j722s` natively. `validate_all.sh` rejects `am62d` |

## Build with `build_tvm.sh`

`build_tvm.sh` builds the DSP runtime, the C7x firmware and ARM client, TVM
core, and the two wheels for one board. Install the TI toolchains and SDKs
first and export their paths (`TI_CGT_C7000_PATH`, `TI_SYSCONFIG_ROOT`,
`PSDK_INSTALL_PATH`, `MCU_PLUS_SDK_PATH`, `MMALIB_PATH`, `C7X_MMA_TIDL_PATH`,
`ARM64_GCC_PATH`). The script's built-in defaults are developer-specific
`/opt/ti` locations, so set your own.

```bash
# First time: create the Python environment and build everything
./build_tvm.sh --board am62d --setup-venv --all

# Or pick steps: --dsp-runtime, --firmware, --x86, --aarch64
./build_tvm.sh --board beagley-ai --firmware --x86 --aarch64

# Build the firmware + arm64 wheel and copy them to the board
./build_tvm.sh --board am62d --firmware --aarch64 --evm-host <board-ip>
```

- `--board` is required (`j722s`, `beagley-ai` or `am62d`). `--tidl`
  defaults to `ON` (`OFF` on beagley-ai); `--ddr` does not apply to am62d.
  The runtime and firmware must be built with the same `--board`/`--ddr`.
- TVM core builds into `build-ci-c7x/`, so a native `build/` is left untouched.
- Outputs: `packaging/ti_dsp/staging-x86/dist/*.whl`
  (`ti_tvm` (x86), installed on the dev host) and
  `packaging/ti_dsp/staging-arm64/dist/*.whl` (`ti_tvm` (aarch64),
  installed on the board).
- `--evm-host` copies the firmware and ARM client to the board; reboot it so
  remoteproc loads the new firmware.

The full option reference, environment setup and troubleshooting are in
[Building with `build_tvm.sh`](build-script.md).

### Compile and run YAMNet

`python/tvm/ti_example/tvm_example.py` compiles and runs the models listed in
its `config.yaml`; YAMNet ships with its input and a reference output.

```bash
uv pip install packaging/ti_dsp/staging-x86/dist/*.whl
export TI_CGT_C7000_PATH=...        # the C7000 compiler; cmake must be on PATH
cd python/tvm/ti_example

# Compile for the board: builds the host-emulation and board artifacts
python tvm_example.py --compile --models yamnet --board am62d

# Run in x86 host emulation (no board needed)
python tvm_example.py --infer --models yamnet --board am62d
```

To run on the board, copy `python/tvm/ti_example` and the arm64 wheel there,
`pip install` the wheel, and run `python tvm_example.py --infer --models yamnet --board am62d` on the board. Artifacts land under `model-artifacts/<model>/`.

## Overview of the Docker / `validate_all.sh` path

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
   about three and a half hours on BeagleY-AI; to only deploy, see
   [Deploying without the test run](#deploying-without-the-test-run).

Steps 3-5 need a board set up once beforehand: flashed with the official
Armbian image, reachable as `root@beagley-ai`, with the vision-apps memory
map enabled. See [Setting Up the BeagleY-AI
Board](#setting-up-the-beagley-ai-board).

`--x86-wheel <path>` / `--deb <path>` on `validate_all.sh` each accept
an exact file or a directory to glob, so packages you didn't build
locally -- e.g. downloaded from the `c7x-build-wheels.yml` GitHub
Actions nightly artifact -- can be deployed and validated against real
hardware without a local `build_all.sh` run first. To install the
board package by hand instead, see [Deploying without the test
run](#deploying-without-the-test-run).

## Dependencies

The Docker image below installs all of these. If you build outside it,
`TI_CGT_C7000_PATH` must point at the compiler installation; the build
scripts and CMake files stop with an error when it is unset and do not
search for one.

| Dependency | Version | Where to get it |
|------------|---------|-----------------|
| TI C7000 code generation tools (`cl7x`) | 6.2.1.LTS | <https://www.ti.com/tool/C7000-CGT> |
| TI SysConfig | 1.28 (the 11.02 MCU+ SDK needs at least 1.26.2) | pinned in `docker/Dockerfile.ci_c7x` |
| TI Processor SDK RTOS (J722S) | 11.02.01.03 for BeagleY-AI, 11.00.00.06 for `j722s` | pinned in `docker/Dockerfile.ci_c7x` and `tests/ti-dsp-runtime/Jenkinsfile` |

### Installing without Docker

The Docker image is the tested path. To set up a host directly, install
the following; `docker/Dockerfile.ci_c7x` is the source of truth for the
system packages and `tests/ti-dsp-runtime/setup_test_env.sh` for the Python
environment, so check them if this list and a build disagree. The image is
based on Ubuntu 24.04; other distributions have not been tried.

System packages (Ubuntu 24.04 names):

```bash
sudo apt-get install -y --no-install-recommends \
    adduser apt-transport-https ca-certificates ccache cmake curl g++ gdb git \
    graphviz libcurl4-openssl-dev libgl1 libglib2.0-0 libopenblas-dev \
    libssl-dev libtinfo-dev libz-dev llvm-18-dev make ninja-build \
    openssh-client parallel pkg-config python3-dev sudo unzip wget \
    g++-aarch64-linux-gnu gcc-aarch64-linux-gnu
```

`g++-aarch64-linux-gnu` and `gcc-aarch64-linux-gnu` cross-compile the Arm
client that runs on the board. `libgl1` and `libglib2.0-0` are needed by
OpenCV, which the YOLO tests import. `openssh-client` is used to deploy to
and run on the board.

Tools and SDKs from TI, installed to a location of your choice and exported
as environment variables:

```bash
export TI_CGT_C7000_PATH=<path to TI C7000 CGT>
export TI_SYSCONFIG_ROOT=<path to SysConfig>
export PSDK_INSTALL_PATH=<path to TI Processor SDK RTOS for J722S>
# MCU_PLUS_SDK_PATH and MMALIB_PATH are derived from PSDK_INSTALL_PATH
# unless set explicitly.
```

Python: install [`uv`](https://docs.astral.sh/uv/), then from the repository
root run the script that creates `.venv` and installs the pinned packages
(numpy, pytest, torch, torchvision, torchao, transformers, ultralytics and the
patched `tvm-ffi`):

```bash
source tests/ti-dsp-runtime/setup_test_env.sh
```

It also needs the torchvision model weights cached under
`$TORCH_HOME/hub/checkpoints` (default `~/.cache/torch`); the script stops
with the command to populate them if they are missing.

Sourcing the script also activates `.venv` in the current shell. Run
`build_all.sh --wheels` from a shell where `.venv` is active (in a new shell,
`source .venv/bin/activate` first): the wheel build runs `python -m build
--no-isolation`, which needs the venv's `python` and its `build` and
`setuptools` packages, and stops with `python: command not found` without
them.

This path has not been built end to end from a clean host as part of this
change.

## Docker (recommended self-contained build environment)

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
copied into or built inside the image itself. Scoped to BeagleY-AI only
today.

See `docker/README_c7x.md` in the source tree for the SSH/torch cache
mount details, why `PYTHONPATH` gets explicitly unset before testing,
and how this wires into Jenkins.

## Setting Up the BeagleY-AI Board

Step 3 above, and every `c7x_dload` run, needs a board you can reach as
`root@beagley-ai` over SSH, running the BeagleBoard vendor kernel with the
memory carveouts the firmware uses. These steps set one up from the official
Armbian image. They were tested with Armbian 26.11.3 Minimal (Debian 13
trixie, kernel `6.12.49-vendor-k3-beagle`); newer images from
<https://armbian.com/boards/beagley-ai> have not been tried.

You need a microSD card of 8 GB or more, a card reader on the dev host, and
an Ethernet connection for the board.

### 1. Download and flash the image

On the dev host:

```bash
curl -LO https://dl.armbian.com/beagley-ai/archive/Armbian_26.11.3_Beagley-ai_trixie_vendor_6.12.49_minimal.img.xz
curl -LO https://dl.armbian.com/beagley-ai/archive/Armbian_26.11.3_Beagley-ai_trixie_vendor_6.12.49_minimal.img.xz.sha
sha256sum -c Armbian_26.11.3_Beagley-ai_trixie_vendor_6.12.49_minimal.img.xz.sha
```

Find the card's device name. It is the removable disk whose size matches
the card, for example `sda`:

```bash
lsblk -o NAME,SIZE,TRAN,MODEL
```

Write the image to it, replacing `/dev/sdX` with that device. This erases
the card, and writing to the wrong device erases that disk instead:

```bash
xz -dc Armbian_26.11.3_Beagley-ai_trixie_vendor_6.12.49_minimal.img.xz | \
    sudo dd of=/dev/sdX bs=4M conv=fsync status=progress
```

[Armbian Imager](https://imager.armbian.com) or balenaEtcher can write the
image instead.

### 2. First boot and login

Put the card in the board, connect Ethernet, and power it on. The board
gets its address from DHCP; find it in your router's list of DHCP clients
(the hostname is `beagley-ai`), or log in on the board directly and run
`ip addr` -- the [BeagleY-AI Quick
Start](https://docs.beagleboard.org/boards/beagley/ai/02-quick-start.html)
covers the ways to connect. Reserving that address for the board in the
router keeps it from changing.

Log in as root with the default password `1234`:

```bash
ssh root@<board-ip>
```

Armbian then runs its first-login setup: it asks for a new root password,
creates a user account (required, but not used by anything here), and sets
the locale and time zone. Every step below runs as root, as do the deploy
scripts and tests.

### 3. SSH key and host alias

The scripts and tests reach the board as `root@beagley-ai`. On the dev
host, install your SSH key for root:

```bash
ssh-copy-id root@<board-ip>
```

and add to `~/.ssh/config`:

```
Host beagley-ai
    HostName <board-ip>
    User root
```

Check that `ssh beagley-ai uname -r` logs in without a password and prints
`6.12.49-vendor-k3-beagle`.

### 4. Enable the vision-apps memory map

The firmware and the Arm client use a 512 MB shared-memory carveout at
`0x8a0000000` and a C7x DDR region at `0x880000000`. The device tree overlay
`k3-j722s-edgeai-apps.dtbo`, which ships in the image, defines both; it is
not enabled by default. On the board:

```bash
cp /boot/uEnv.txt /boot/uEnv.txt.orig
printf '%s\n' 'dorprocboot=0' 'name_overlays=ti/k3-j722s-edgeai-apps.dtbo' >> /boot/uEnv.txt
reboot
```

After the reboot, the carveout's DMA heap exists:

```bash
ssh beagley-ai ls /dev/dma_heap/
# carveout_vision_apps_shared-memories  linux-cma-buffers@8c0000000  system
```

Without it, `c7x_compute` cannot allocate its shared buffers. Until the
firmware is deployed, the C7x remoteproc stays offline, and `dmesg` logs
`Direct firmware load ... failed with error -2` for the cores that have no
firmware; both are expected.

### 5. Refresh the package index

The board runtime is a `.deb` that depends on `python3-numpy`, which apt
installs with it. Make sure apt can fetch it; on the board:

```bash
apt-get update
```

A later `apt-get install` can end with `E: Packages were downgraded and -y
was used without --allow-downgrades`. That comes from Armbian's own update
check, which apt runs afterwards, not from the package being installed, and
it can be ignored.

The board is now ready for step 3 of the [Overview](#overview),
`validate_all.sh`, which deploys the firmware and validates it. On a board
set up this way, it passes all 79 quantized model tests and runs both
examples.

### Deploying without the test run

`validate_all.sh` deploys and then runs the examples and the quantized test
suite. To deploy only, install the `.deb` that `build_all.sh --wheels` writes
to `packaging/ti_dsp/staging-deb/dist/`:

```bash
scp packaging/ti_dsp/staging-deb/dist/tvm-ti-c7x-inference_*_arm64.deb beagley-ai:/tmp/
ssh beagley-ai 'apt-get install -y /tmp/tvm-ti-c7x-inference_*_arm64.deb && reboot'
```

The package installs the firmware to `/lib/firmware/j722s-c71_0-fw`,
`c7x_compute` to `/usr/bin`, `libc7x_arm_runtime.so` to
`/usr/lib/aarch64-linux-gnu`, its header to `/usr/include/c7x` and the
Python API to `/usr/lib/python3/dist-packages`; the reboot starts the new
firmware. `apt-get remove tvm-ti-c7x-inference` removes every file it
installed. Then check that the firmware came up, as below.

## Confirming the Board Is Alive

`validate_all.sh` already health-checks the board itself (step 3 above),
but to check by hand after any deploy -- `validate_all.sh`, or a manual
`deploy-c7x.sh`/`arm/build.sh deploy` -- confirm the firmware actually
came up before running a model:

```bash
ssh root@beagley-ai c7x_compute ping   # or: status
```

For the firmware's own hardware regression suite and a C++ API smoke
test against live firmware, see [Verifying Your
Deployment](../contributor-guide/testing/verifying-deployment.md) in the
contributor guide.

## Compile and Run a Model

### `compile_model`

`tvm.contrib.c7x.compile_model` (in the `ti_tvm` (x86) wheel) is the
single entry point from a model to a board or host-emulation artifact. It
loads the ONNX model, optionally runs the TIDL offload, builds the C sources
and links them:

```python
from tvm.contrib.c7x import compile_model

ok = compile_model(
    platform="am62d",                    # j722s | beagley-ai | am62d
    compile_for_device=["pc", "evm"],    # pc = host emulation, evm = board
    compile_options={},
    artifacts_dir="model-artifacts/model",
    model_path="model.onnx",
    input_shape_dict={"input": [1, 3, 224, 224]},
)
# ok is True when both built; the artifacts are
#   model-artifacts/model/lib0.out.c7x_dload   (board)
#   model-artifacts/model/cg_dsp.c7x_host      (host emulation)
```

It builds the `c_static_lib` target string for the board for you
(`-tidl-kernels=0` on beagley-ai, the smaller L2 on am62d, `-mmalib=1` by
default), so you don't write one. For `c7x_dload` it first checks the request
against the firmware's `manifest.json` (see
[Firmware manifest check](compilation.md#firmware-manifest-check)). With both
devices, a failure in one is printed and the other still builds, and
`compile_model` returns `False`. Pass
`compile_options={"profile_layers": True}` for per-layer cycle profiling.

Build settings go in one `compile_options` dict, for example a block read
from a config file. `tidl`, `mmalib`, `tidl_kernels` and `profile_layers` are
keys of that dict, and every other key is passed to TIDL as an import option.
`advanced_options:calibration_frames` also sets how many `calibration_input_list`
frames are used; a single frame is repeated. `platform` is the exception: it is a
`compile_model` argument, not a `compile_options` key:

```python
ok = compile_model(
    platform="am62d",
    compile_for_device=["pc", "evm"],
    compile_options={"tidl": True,
                     "advanced_options:calibration_frames": 2},
    artifacts_dir="model-artifacts/model",
    calibration_input_list=calib_frames,
    model_path="model.onnx",
    input_shape_dict={"input": [1, 3, 224, 224]},
)
``` Run the resulting
`lib0.out.c7x_dload` on the board with `C7xVirtualMachine` (see
[Inference API](inference-api.md)).

### Further examples

For full runnable examples of both offload APIs -- YOLO26 object
detection via the Python API (with optional MMALIB offload visualization
and per-layer cycle profiling), and ResNet-18 classification via the C++
API -- quantizing, compiling, deploying, and running end-to-end on a real
BeagleY-AI/AM67A board, see [Examples: YOLO26 &amp; ResNet-18](examples.md).
See `tests/ti-dsp-runtime/dsp-cpp/dsp_utils.py` in the source tree for
the lower-level build and deploy pipeline used by all pytest tests.

See [Deploying Firmware](deploying-firmware.md) for building/deploying
`libc7x_arm_runtime.so` and the firmware itself, including
troubleshooting and recovery procedures.

## MMALIB Offloading

For ops in MMALIB's supported set, `-mmalib=1` routes them directly to
TI's MMALIB library, which programs the C7x MMA coprocessor via a
`call_extern` from the single generated `lib0.c` to an MMALIB wrapper,
with quantization scale/shift/bias folded in at compile time:

```
target = "c_static_lib -mcpu=c7x -mmalib=1"
```

A single 64ch 56×56 int8 conv2d layer takes ~45M cycles as C7x
code; the same layer takes ~1.67M cycles via the MMA coprocessor (27x),
dropping to ~477K cycles (96x) when input data is staged into L2 SRAM
via DMA before the MMA call.

This offload only applies to ops that were quantized to int8/int16 in the
first place -- see [Quantization](quantization.md) for how models in this
repo get there (PT2E + `C7xMMAQuantizer`) and how to confirm a given op
actually reached MMALIB rather than falling through to scalar loop
codegen. See [Compilation](compilation.md) for the `relax.build` /
`export_library` / DLOAD-build sequence that turns this target string
into a runnable module.

```bash
# Quick MMALIB kernel unit tests, host emulation
pytest --rootdir=tests/ti-dsp-runtime tests/ti-dsp-runtime/mmalib-tests/ -m quick --dsp-mode=c7x_host -v

# Full quantized model with MMALIB (AM67A hardware)
pytest --rootdir=tests/ti-dsp-runtime tests/ti-dsp-runtime/dsp-tests/test_quantized_resnet_dsp.py \
    -v --dsp-mode=c7x_dload --use-cpp-api --mmalib --profile
```

See [MMALIB Integration](../contributor-guide/backend/mmalib-integration.md)
for the full QDQ fusion pipeline, supported-op constraints, per-model
performance, and the firmware/codegen build flags that scope
BeagleY-AI to MMALIB alone.

## TIDL Offloading

On AM67A (`j722s`) and AM62D, TIDL offload hands supported subgraphs of a
float32 model to TIDL, which quantizes them to int8 with your calibration
data and runs them on the MMA. The rest of the model stays in TVM. BeagleY-AI
firmware is built without TIDL, so this path does not apply there.

The simplest way is `compile_model`, which runs the TIDL import once and
builds every requested target from it:

```python
from tvm.contrib.c7x import compile_model

ok = compile_model(
    platform="am62d",
    compile_for_device=["pc", "evm"],
    compile_options={"tidl": True},
    artifacts_dir="model-artifacts/model",
    calibration_input_list=calib_frames,   # [{input_name: array}, ...]; required
    model_path="model.onnx",
    input_shape_dict={"input": [1, 3, 224, 224]},
)
```

To work with the partition/import stages yourself, use
`TIDLOffloadCompiler` directly:

```python
from tvm.relax.backend.tidl import TIDLOffloadCompiler

compiler = TIDLOffloadCompiler(config={
    "board": "j722s",
    # The backend takes positional frames, unlike compile_model's dicts:
    # one (1, C, H, W) array per frame, or a list of arrays per frame.
    "calibration_inputs": calib_frames,
    "num_calibration_frames": len(calib_frames),
})
result = compiler.build(mod, params=params, exec_mode="c7x_dload")
# result.module_path -> lib0.out, loaded on the board like any other module
```

`exec_mode="c7x_host"` builds an x86 host-emulation executable instead, with no
board needed.

### TIDL tools

Compiling needs TI's prebuilt TIDL tools: the TIDL import library, the tools
it runs, and the TIDL and MMALIB libraries for host emulation. The
`ti_tvm` (x86) wheel includes them in `tvm/data/ti_dsp/tidl`, and
`TIDLOffloadCompiler` uses that copy by default, so a wheel install needs no
TI SDK and no environment variables.

To use a different set of TIDL tools, pass the directory that holds them:

```python
compile_model(..., compile_options={"tidl": True, "tidl_tools_path": "/path/to/tidl"})
TIDLOffloadCompiler(config={"tidl_tools_dir": "/path/to/tidl", ...})
```

It must be the directory that contains `tidl_tools/`, with the same layout as
`tvm/data/ti_dsp/tidl` (see [the structure in the compile API
reference](compile-api.md#tidl-tools-directory), and [TIDL tools
directory](../contributor-guide/backend/tidl-integration.md#tidl-tools-directory)
for staging it).
If it is missing or incomplete, compilation fails with an error that names the
missing files; it does not fall back to the packaged copy. No environment
variable selects the TIDL tools. `TIDLOffloadCompiler` itself takes the
directory as `config["tidl_tools_dir"]` and rejects a `tidl_tools_path` key;
`compile_model` accepts `compile_options["tidl_tools_path"]` and passes it on
as `tidl_tools_dir`.

**Firmware.** A TIDL `lib0.out` calls into the TIDL runtime built into the
`c7x_compute` firmware, so the board needs firmware service version 4.2.0 or
later (`c7x_compute status` prints the version). Install the firmware from the
same release as the wheel; see [Deploying Firmware](deploying-firmware.md).

See [TIDL Integration](../contributor-guide/backend/tidl-integration.md) for
the supported ops, the full configuration, and how the tools directory is built.
