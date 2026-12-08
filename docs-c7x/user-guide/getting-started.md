# Getting Started

This page takes you from a source checkout to a model running on the C7x:
build the compiler and the board software, set up a board, and compile and
run a model. Three boards are supported, all with Arm cores and a C7x DSP
(see [Supported boards](#supported-boards)):

- **AM67A / J722S EVM** (`j722s`): TIDL and MMALIB offload.
- **BeagleY-AI** (`beagley-ai`): the same J722S SoC with 4 GB of DDR;
  MMALIB offload only.
- **AM62D EVM** (`am62d`): a C7504 core; TIDL and MMALIB offload.

## Choose a path

There are two ways to build, and they produce the same wheels, firmware and
compiler. Pick by what you want to do:

| Path | Use it for | Boards |
| ---- | ---------- | ------ |
| [`build_tvm.sh` + `compile_model`](#build-with-build_tvmsh) | Day-to-day development: build one board's pieces, compile your own ONNX model, run it | `j722s`, `beagley-ai`, `am62d` |
| [Docker + `build_all.sh` + `validate_all.sh`](docker-build.md) | A clean, self-contained build and a full hardware validation run | `beagley-ai` in Docker; `j722s` natively. `validate_all.sh` does not support `am62d` |

If you only want to see a model run on a BeagleY-AI board, the Docker path is
the shortest: three commands once the board is set up. Both paths need the TI
toolchains and SDKs (see [Prerequisites](build-script.md#1-prerequisites)),
which the Docker image already contains.

A BeagleY-AI board needs a one-time setup first, whichever path you use; see
[Setting Up the BeagleY-AI Board](beagley-ai-setup.md). AM67A and AM62D EVMs
run TI's Processor SDK Linux; see [Deploying Firmware](deploying-firmware.md).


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
./build_tvm.sh --board j722s --firmware --x86 --aarch64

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
- On BeagleY-AI the board runtime is a `.deb`, not the aarch64 wheel:
  `--aarch64` builds `packaging/ti_dsp/staging-deb/dist/tvm-ti-c7x-inference_*_arm64.deb`,
  installed on the board with `apt-get install` (see [Deploying without the
  test run](beagley-ai-setup.md#deploying-without-the-test-run)).
  `--firmware --evm-host` doesn't copy files on BeagleY-AI, since the `.deb`
  installs them.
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

Artifacts land under `model-artifacts/<model>/`.

To run on the board, copy `python/tvm/ti_example` and the arm64 wheel there
and `pip install` the wheel. Then, on the board, run
`python tvm_example.py --infer --models yamnet --board am62d`.

## Build with Docker

`docker/Dockerfile.ci_c7x` bundles the TI compiler, SDKs and cross-compiler, so
nothing but Docker is installed on the host. Three commands build everything
for BeagleY-AI, deploy it to a board, and run the examples and the hardware
tests:

```bash
docker build -t tvm.ci_c7x:latest --build-arg BASE_IMAGE=ubuntu:24.04 \
  -f docker/Dockerfile.ci_c7x docker/
docker/bash.sh tvm.ci_c7x -- bash src/runtime/ti_dsp/build_all.sh --board beagley-ai --wheels
docker/bash.sh --net=host ... tvm.ci_c7x -- bash src/runtime/ti_dsp/validate_all.sh --board beagley-ai
```

The full flow, including the proxy, SSH and cache mounts left out above, is in
[Building and Validating with Docker](docker-build.md).

## Confirming the Board Is Alive

`validate_all.sh` checks the board's health itself. After a deploy by hand
(the BeagleY-AI `.deb`, `build_tvm.sh --evm-host`, or `deploy-c7x.sh` and
`arm/build.sh deploy`), check that the firmware came up before running a
model:

```bash
ssh root@beagley-ai c7x_compute ping   # or: status
# AM67A and AM62D EVMs: c7x_compute is in /usr/local/bin, off the ssh PATH
ssh root@am67a /usr/local/bin/c7x_compute ping
```

For the firmware's own hardware regression suite and a C++ API smoke
test against live firmware, see [Verifying Your
Deployment](../contributor-guide/testing/verifying-deployment.md) in the
contributor guide.

## Compile and Run a Model

### `compile_model`

There are two ways to compile, compared in [Compiling a
Model](compilation.md): `compile_model`, below, for ONNX models and TIDL
offload, and the lower-level [`relax.build`
path](compile-relax-build.md) that the PyTorch examples and test suites use.

`tvm.contrib.c7x.compile_model` (in the `ti_tvm` (x86) wheel) is the
single entry point from a model to a board or host-emulation artifact. It
loads the ONNX model, optionally runs the TIDL offload, builds the C sources
and links them (see [Compiling with `compile_model`](compile-model.md) for
the full reference):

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
[Firmware manifest check](compile-model.md#firmware-manifest-check)). With both
devices, a failure in one is printed and the other still builds, and
`compile_model` returns `False`. Pass
`compile_options={"profile_layers": True}` for per-layer cycle profiling.

Build settings go in one `compile_options` dict, for example a block read
from a config file. `tidl`, `mmalib`, `tidl_kernels` and `profile_layers` are
keys of that dict, and every other key is passed to TIDL as an import option.
`platform` is not a `compile_options` key; it is an argument to
`compile_model`. `advanced_options:calibration_frames` also sets how many
`calibration_input_list` frames are used; a single frame is repeated:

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
```

Run the resulting `lib0.out.c7x_dload` on the board with `C7xVirtualMachine`
(see [Inference API](inference-api.md)).

### Further examples

[Examples: YOLO26 &amp; ResNet-18](examples.md) has two full runnable
examples that quantize, compile, deploy and run a model end to end on a
BeagleY-AI or AM67A board: YOLO26 object detection with the Python API (with
optional MMALIB offload visualization and per-layer cycle profiling), and
ResNet-18 classification with the C++ API.
See `tests/ti-dsp-runtime/dsp-cpp/dsp_utils.py` in the source tree for
the lower-level build and deploy pipeline used by all pytest tests.

See [Deploying Firmware](deploying-firmware.md) for building/deploying
`libc7x_arm_runtime.so` and the firmware itself, including
troubleshooting and recovery procedures.

## MMALIB Offloading

`-mmalib=1` sends the ops MMALIB supports to TI's MMALIB library, which
runs them on the C7x MMA coprocessor. The generated `lib0.c` calls an MMALIB
wrapper through `call_extern`, with the quantization scale, shift and bias
folded in at compile time:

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
codegen. See [Compiling with `relax.build`](compile-relax-build.md) for
the `relax.build` / `export_library` / DLOAD-build sequence that turns this
target string into a runnable module.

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
reference](compile-model.md#tidl-tools-directory), and [TIDL tools
directory](../contributor-guide/backend/tidl-integration.md#tidl-tools-directory)
for staging it).
If it is missing or incomplete, compilation fails with an error that names the
missing files; it does not fall back to the packaged copy. No environment
variable selects the TIDL tools. `TIDLOffloadCompiler` itself takes the
directory as `config["tidl_tools_dir"]` and rejects a `tidl_tools_path` key;
`compile_model` accepts `compile_options["tidl_tools_path"]` and passes it on
as `tidl_tools_dir`.

**Firmware.** A TIDL `lib0.out` calls into the TIDL runtime built into the
`c7x_compute` firmware. Install the firmware from the same release as the
wheel; the Arm client refuses firmware with a different major service version
(`c7x_compute status` prints it). See [Deploying Firmware](deploying-firmware.md).

See [TIDL Integration](../contributor-guide/backend/tidl-integration.md) for
the supported ops, the full configuration, and how the tools directory is built.

## Supported boards

| Board | `--board` | DSP core | Offload | Board runtime |
| ----- | --------- | -------- | ------- | ------------- |
| AM67A / J722S EVM | `j722s` | C7524 | TIDL + MMALIB | aarch64 wheel |
| BeagleY-AI | `beagley-ai` | C7524 | MMALIB only | `.deb` |
| AM62D EVM | `am62d` | C7504 | TIDL + MMALIB | aarch64 wheel |

The board selects the SDK, the firmware's memory map and which kernels the
firmware links, so the runtime, the firmware and every compiled model must use
the same `--board`. See [Deploying Firmware](deploying-firmware.md) for the
per-board firmware details.
