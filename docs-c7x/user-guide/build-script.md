# Building with `build_tvm.sh`

`build_tvm.sh` builds the TI C7x pieces of this repo for one board: the DSP
runtime library, the C7x firmware and ARM client, TVM core, the x86 compile
wheel, and the board runtime package that runs on the device. That package is
the arm64 wheel on `j722s` and `am62d`, and the `tvm-ti-c7x-inference` `.deb`
on `beagley-ai`. `./build_tvm.sh --help` prints the option and variable
reference; this guide covers setup and typical workflows.

## 1. Prerequisites

The [Docker image](docker-build.md) has all of this installed; this section is
for building on the host. `docker/Dockerfile.ci_c7x` is the source of truth
for the packages and versions, so check it if this list and a build disagree.

### 1.1 Host system packages (Ubuntu 22.04 / 24.04, x86_64)

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build pkg-config git curl \
    python3-dev llvm-15-dev ccache \
    g++-aarch64-linux-gnu gcc-aarch64-linux-gnu openssh-client libgl1 libglib2.0-0
```

- `llvm-15-dev` is what the TVM core build looks for by default
  (`/usr/lib/llvm-15/cmake`). With another LLVM (the Docker image uses
  `llvm-18-dev`), export `LLVM_DIR`. If LLVM is absent, CMake searches on its
  own.
- `ccache` is optional; the script uses it automatically when found.
- `g++-aarch64-linux-gnu` and `gcc-aarch64-linux-gnu` cross-compile the Arm
  client that runs on the board. To use them instead of TI's Arm toolchain,
  export `ARM64_GCC_PATH=` (empty) and `CROSS_COMPILE=aarch64-linux-gnu-` (see
  section 2.1).
- `openssh-client` deploys to and runs on the board. `libgl1` and
  `libglib2.0-0` are needed by OpenCV, which the YOLO tests import.
- `dpkg-deb` (from the `dpkg` package, present on Ubuntu) builds the BeagleY-AI
  board `.deb`.
- The repo's submodules and `3rdparty/` dependencies must be present:
  `git submodule update --init --recursive`.

### 1.2 TI tools and SDKs

Install these yourself, to a location of your choice, and point the variables
in section 2.1 at them. The build scripts and CMake files stop with an error
when `TI_CGT_C7000_PATH` is unset; they don't search for a compiler.

| Dependency | Version | Where to get it |
|------------|---------|-----------------|
| TI C7000 code generation tools (`cl7x`) | 6.2.1.LTS | <https://www.ti.com/tool/C7000-CGT> |
| TI SysConfig | 1.28 (the 11.02 MCU+ SDK needs at least 1.26.2) | pinned in `docker/Dockerfile.ci_c7x` |
| TI Processor SDK RTOS (J722S) | 11.02.01.03 for BeagleY-AI, 11.00.00.06 for `j722s` | pinned in `docker/Dockerfile.ci_c7x` and `tests/ti-dsp-runtime/Jenkinsfile` |
| TI FreeRTOS SDK (AM62D) and MMALIB | FreeRTOS SDK 12.00.00.12, MMALIB 11.02.00.06 | pinned in `tests/ti-dsp-runtime/Jenkinsfile` |
| `c7x-mma-tidl`, built (TIDL import library and algo libs; `--tidl ON` only) | branch `tvm-relax-am62d-12.00.00.00` for TVM 0.27 | see [TIDL Integration](../contributor-guide/backend/tidl-integration.md) |

The model tests also need the torchvision model weights cached under
`$TORCH_HOME/hub/checkpoints` (default `~/.cache/torch`).
`tests/ti-dsp-runtime/setup_test_env.sh` stops with the command to populate
them if they are missing.

### 1.3 Python environment tooling

The wheel steps run `python -m build`, and the TVM Python tests need the pinned
packages (numpy, torch, transformers, ultralytics, ...), listed in
`tests/ti-dsp-runtime/requirements/`. The script can create and populate an
environment for you (section 2.2), using either **uv** or
**pyenv + pyenv-virtualenv**. Install only the one you choose. `uv` is needed
in both cases, because it does the package installs.

**uv** (required)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

`--setup-venv` uses `uv venv --python 3.12`, which downloads Python 3.12 if the
machine has none, so no system Python 3.12 is needed.

**pyenv + pyenv-virtualenv** (only for `--setup-pyenv`)

```bash
sudo apt-get install -y make libssl-dev zlib1g-dev libbz2-dev libreadline-dev \
    libsqlite3-dev libncursesw5-dev xz-utils tk-dev libxml2-dev libxmlsec1-dev \
    libffi-dev liblzma-dev
curl https://pyenv.run | bash     # installs pyenv and pyenv-virtualenv
```

Add to `~/.bashrc`, then open a new shell:

```bash
export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init - bash)"
eval "$(pyenv virtualenv-init -)"
```

The first `--setup-pyenv` run compiles Python 3.12 from source, which takes a
few minutes and needs the packages above.

## 2. Using the build script

### 2.1 Configuring paths

The TI toolchains and SDKs are not downloaded by the script; install them
yourself and tell the script where they are by exporting the variables below.
The script has a default for each, but those are developer-specific, so always
export your own (the header of `build_tvm.sh` has the full list).

| Variable              | Purpose                                                                                                                                                     |
| --------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `TI_CGT_C7000_PATH` | TI C7000 compiler (`ti-cgt-c7000_*`). Needed for DSP runtime and firmware.                                                                                |
| `TI_SYSCONFIG_ROOT` | SysConfig root. Needed for DSP runtime and firmware.                                                                                                        |
| `PSDK_INSTALL_PATH` | Board SDK root holding `ivision/` and `c7x-mma-tidl/`. Needed for DSP runtime and firmware.                                                             |
| `MCU_PLUS_SDK_PATH` | MCU+/FreeRTOS SDK. Needed for DSP runtime and firmware.                                                                                                     |
| `MMALIB_PATH`       | MMALIB. Needed for DSP runtime and firmware.                                                                                                                |
| `C7X_MMA_TIDL_PATH` | Already-built `c7x-mma-tidl`. Needed for firmware and the x86 wheel with `--tidl ON`.                                                                   |
| `ARM64_GCC_PATH`    | aarch64 cross-toolchain root (`aarch64-none-linux-gnu-`). Needed for firmware. Set it empty to use a toolchain already on `PATH`, and set `CROSS_COMPILE` to its prefix (`aarch64-linux-gnu-` for Ubuntu's `g++-aarch64-linux-gnu`). |
| `LLVM_DIR`          | LLVM CMake config directory for the TVM core build (optional).                                                                                              |

An AM62D example:

```bash
export TI_CGT_C7000_PATH=$HOME/ti/ti-cgt-c7000_6.2.1.LTS
export TI_SYSCONFIG_ROOT=$HOME/ti/sysconfig_1.26.2
export PSDK_INSTALL_PATH=$HOME/ti/am62d
export IVISION_PATH=$PSDK_INSTALL_PATH/ivision
export MCU_PLUS_SDK_PATH=$PSDK_INSTALL_PATH/freertos_sdk_am62dx_12_02_00_00
export MMALIB_PATH=$PSDK_INSTALL_PATH/mmalib_12_01_00_09
export C7X_MMA_TIDL_PATH=$PSDK_INSTALL_PATH/c7x-mma-tidl
export ARM64_GCC_PATH=$HOME/ti/arm-gnu-toolchain-15.2.rel1-x86_64-aarch64-none-linux-gnu
```

If you don't export them, `build_tvm.sh` sets these from `PSDK_INSTALL_PATH`,
the same way for every board:

- `MCU_PLUS_SDK_PATH` as `$PSDK_INSTALL_PATH/mcu_plus_sdk`
- `MMALIB_PATH` as `$PSDK_INSTALL_PATH/mmalib_11_02_00_06`
- `IVISION_PATH` as `$PSDK_INSTALL_PATH/ivision` (by the firmware build)

`C7X_MMA_TIDL_PATH` has a developer-specific default, so export it. Export
`MMALIB_PATH` for any other MMALIB version: the script's default does not
change with `--board`. (Running the firmware's `build.sh` or CMake directly
derives a per-board MMALIB instead: `mmalib_12_01_00_09` on am62d,
`mmalib_11_02_00_11` on beagley-ai, `mmalib_12_01_00_01` on j722s.)

The script checks that the paths needed by the selected steps exist, and stops
with a `MISSING:` list if not.

### 2.2 Python environment setup

Pick one. The setup runs first, then continues with any build steps you list.
The two flags are mutually exclusive. Both install
`tests/ti-dsp-runtime/requirements/`, the same packages
`tests/ti-dsp-runtime/setup_test_env.sh` installs for the Docker validation
run, so the environment can also run the test suites. To run them from the
source tree rather than against the installed wheel, also install the patched
`tvm-ffi` (`bash patches/apply.sh && uv pip install -e 3rdparty/tvm-ffi`), as
`setup_test_env.sh` does.

| Flag | Purpose | Default |
| --- | --- | --- |
| `--setup-venv` | Create a uv venv at `$VENV_BUILD`, else `<repo>/.venv`, and install the dependencies. | Off; the active environment (or `VENV_BUILD`) is used |
| `--setup-venv <name>` | Same, and show `(<name>)` as the prompt when the venv is activated. | `tvm-build` |
| `--setup-pyenv` | Create a pyenv-virtualenv and install the dependencies. | Off; name `tvm-build` when given without one |
| `--setup-pyenv <name>` | Same, with the pyenv-virtualenv named `<name>`. | `tvm-build` |

```bash
# uv venv in the repo, with a custom prompt name
./build_tvm.sh --setup-venv tvm --board am62d

# uv venv at a path of your choice
VENV_BUILD=$HOME/envs/tvm ./build_tvm.sh --setup-venv --board am62d

# pyenv-virtualenv
./build_tvm.sh --setup-pyenv tvm-build --board am62d
```

A script cannot activate an environment in your shell. Activate it yourself
afterwards:

```bash
source .venv/bin/activate        # uv venv
pyenv activate tvm-build         # pyenv-virtualenv
```

Notes:

- Setup only creates the environment if it does not exist, and always runs the
  installs. A venv name given later does not rename an existing venv.
- `--setup-pyenv` ignores `VENV_BUILD`; the env lives in
  `~/.pyenv/versions/<name>`. To reuse it in later runs, either activate it
  first or export `VENV_BUILD=~/.pyenv/versions/<name>`.
- Without any setup flag, the wheel steps use the active environment (or
  `VENV_BUILD`, which takes precedence), and stop if the `build` package is
  missing.

### 2.3 Running builds

`--board` is required. Step flags select what to build; when any is given, only
those run. With none, the `BUILD_*` environment variables decide.

| Flag | Purpose | Default |
| --- | --- | --- |
| `--board <name>` | Target board: `j722s`, `beagley-ai` or `am62d`. Required. | None (required) |
| `--all` | Build everything: DSP runtime, firmware, x86 wheel and the board runtime package. | Off |
| `--dsp-runtime` | Build only the DSP runtime library. | Off |
| `--firmware` | Build the C7x firmware and ARM client. Builds the DSP runtime too. | Off |
| `--x86` | Build TVM core and the x86 compile wheel (model compilation host). | Off |
| `--aarch64` | Build the board runtime package (on-device inference): TVM core and the arm64 wheel, or for beagley-ai the `.deb`, which is built from the firmware step's output and needs no TVM core. | Off |
| `--clean` | Remove the build directories of the selected steps for this board first. Never touches the Python environment. | Off; existing build directories are reused |
| `--tidl <ON\|OFF>` | TIDL offload. `--tidl OFF` builds without it. | `ON`; `OFF` for beagley-ai |
| `--mmalib <ON\|OFF>` | Link the MMALIB kernels directly into the firmware. `--tidl OFF --mmalib ON` gives an MMALIB-only build. | `OFF`; `ON` for beagley-ai; always `ON` when TIDL is `ON` |
| `--tidl-kernels <ON\|OFF>` | Link TIDL's standalone C7x kernels into the firmware. Models compiled for firmware without them need `tidl_kernels: false` in `compile_options` (`-tidl-kernels=0`), or `c7x_dload` calls unresolved symbols and the DSP faults at inference. | Follows `--tidl`; always `ON` when TIDL is `ON` |
| `--ddr <4gb\|8gb>` | Shared-DMA DDR size. Not applicable to am62d (ignored with a warning). | `8gb` for j722s, `4gb` for beagley-ai |
| `--evm-host <host>` | Deploy to the board (see below). | Unset; nothing is deployed |

The step flags are all off by default. With none given, the `BUILD_DSP_RUNTIME`,
`BUILD_FIRMWARE`, `BUILD_X86_TVM` and `BUILD_AARCH64_TVM` variables decide, and
each of those defaults to `0`, so nothing builds. Once any step or setup flag is
given, only the steps you named run and the `BUILD_*` variables are ignored.
The Python environment defaults are in section 2.2, and the path defaults in
section 2.1.

Examples:

```bash
# Environment and everything, first time
./build_tvm.sh --board am62d --setup-venv --all

# Rebuild the firmware from scratch
./build_tvm.sh --board am62d --firmware --clean
```

**Deploying to the EVM**

```bash
./build_tvm.sh --board am62d --firmware --aarch64 --evm-host 192.168.1.100
```

| Flag                  | Purpose                                                                                                                                                                                                                                                                                                     |
| --------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--evm-host <host>` | SSH target as a bare host or IP, no `user@` (`EVM_HOST` also works). With `--firmware`, copies the DSP firmware and ARM client to the board as `root` (reboot it to load the new firmware); not on beagley-ai, see below. With `--aarch64`, copies the wheel to root's home, then run `pip install <wheel>.whl` on the board; on beagley-ai it copies the `.deb` to `/tmp` and prints the `apt-get install` command. |

On j722s and am62d, `--firmware` copies the files to these paths on the board
(all as `root`):

| File                | am62d                                    | j722s                                    |
| ------------------- | ---------------------------------------- | ---------------------------------------- |
| DSP firmware        | `/lib/firmware/c7x_compute.out`        | `/lib/firmware/j722s-c71_0-fw`         |
| ARM client          | `/usr/local/bin/c7x_compute`           | `/usr/local/bin/c7x_compute`           |
| ARM runtime library | `/usr/local/lib/libc7x_arm_runtime.so` | `/usr/local/lib/libc7x_arm_runtime.so` |

On beagley-ai the `.deb` installs the firmware, CLI and library under `/usr`, so
`--firmware --evm-host` copies nothing there: a second set in `/usr/local` would
come first on `PATH` and in the loader's search, and dpkg would not know about
it. Deploy with `--aarch64 --evm-host` instead:

```bash
./build_tvm.sh --board beagley-ai --firmware --aarch64 --evm-host beagley-ai
ssh root@beagley-ai 'apt-get install -y /tmp/tvm-ti-c7x-inference_*_arm64.deb && reboot'
```

- The firmware is only copied, not started. Reboot the board so remoteproc
  loads it. The `c7x_compute.out` and `j722s-c71_0-fw` names are the files the
  board's remoteproc configuration loads, so the new firmware replaces the old
  one under that name.

### 2.4 Outputs

| Output       | Location                                                              |
| ------------ | --------------------------------------------------------------------- |
| DSP firmware | `src/runtime/ti_dsp/firmware/c7x/dsp/build<suffix>/c7x_compute.out` |
| ARM client   | `src/runtime/ti_dsp/firmware/c7x/arm/build<suffix>/`                |
| x86 wheel    | `packaging/ti_dsp/staging-x86/dist/*.whl`                           |
| arm64 wheel (j722s, am62d) | `packaging/ti_dsp/staging-arm64/dist/*.whl`           |
| board `.deb` (beagley-ai)  | `packaging/ti_dsp/staging-deb/dist/tvm-ti-c7x-inference_*_arm64.deb` |
| TVM core     | `build-ci-c7x/` (a native `build/` is left untouched)             |

Each wheel is built for one board, which appears in its version's local label.
Every wheel is named `ti_tvm`, e.g.
`ti_tvm-0.27.0+am62d-cp312-none-linux_x86_64.whl`, and the beagley-ai x86 wheel
is `0.27.0+beagley.ai` (PEP 440 doesn't allow `-` in a local label). The x86 and
arm64 wheels differ by platform tag only. The beagley-ai `.deb` is versioned
`0.27.0-1`. `pip show` reports the board, ddr and
TIDL setting in the summary line. All of them install the same `tvm` package,
so installing one board's wheel replaces another's in the same environment.

The part before `+` defaults to `0.27.0` in `build_tvm.sh` (and to TVM's
`__version__` when `build_wheel.sh` is run directly). Set `TI_TVM_VERSION` to
override it, e.g. `TI_TVM_VERSION=1.2.0 ./build_tvm.sh --board j722s --x86`
gives `ti_tvm-1.2.0+j722s`. It must be a PEP 440 version without a `+` part; the
build stops with an error otherwise.

Use the board name (e.g. `am62d`) as the platform name when compiling models
with the x86 wheel.

## 3. Validation

Check the build end to end by compiling and running the YAMNet audio model with
`python/tvm/ti_example/tvm_example.py`. The model, its input
(`data/inputs/yamnet_input.npz`) and a reference output are in the repo, and
`config.yaml` already lists `yamnet`.

### 3.1 On the build machine (x86 host emulation)

Needs the x86 wheel (`--x86`), and `TI_CGT_C7000_PATH` exported and `cmake` on
`PATH` for the compile.

```bash
# 1. Activate the environment and install the x86 wheel
source .venv/bin/activate
uv pip install packaging/ti_dsp/staging-x86/dist/*.whl

# 2. Compile YAMNet (both targets by default; --target c7x_host or c7x_dload picks one)
cd python/tvm/ti_example
python tvm_example.py --compile --models yamnet --board am62d

# 3. Run it in host emulation
python tvm_example.py --infer --models yamnet --board am62d
```

`config.yaml` sets the board with a top-level `board:` field, which a model can
override with its own `board:`. Build settings (`tidl`, `mmalib`, `tidl_kernels`,
`profile_layers`) are keys of its `compile_options` block, and `board` is not
one of them. `--board` overrides every `board:`. Make `mmalib` and
`tidl_kernels` in `config.yaml` match the firmware you built. `compile_model`
already defaults `tidl_kernels` to false for beagley-ai, but `config.yaml` sets
it to `true` explicitly, so set it to `false` there for a BeagleY-AI build. See the
[Compile API Reference](compile-model.md#compile_options) for what each key does.

| Flag                | Purpose                                                                                                                             |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `--compile`       | Compile the selected models into `model-artifacts/<model>/`.                                                                      |
| `--target`        | Comma-separated targets to build: `c7x_host`, `c7x_dload`. Default: both.                                                           |
| `--infer`         | Run inference from existing artifacts (the default). On x86 this uses host emulation.                                               |
| `--models yamnet` | Restrict the run to YAMNet.                                                                                                         |
| `--board am62d`   | Target board for every model; overrides the `board:` in `config.yaml`, both the top-level one and any per-model one. Default: `$BOARD`, else `j722s`. |
| `-dt`             | Force TIDL offload off, to check the plain float32 path.                                                                            |
| `-dm`             | Force MMALIB offload off (`mmalib: false` in `compile_options`) for every model, overriding `config.yaml`. |
| `-v`              | Print extra debug output.                                                                                                           |

### 3.2 On the board (DSP)

On j722s and am62d, this needs the firmware and ARM client deployed
(`--firmware --evm-host <host>`, then reboot) and the arm64 wheel built
(`--aarch64`):

```bash
# On the build machine: copy/mount the example and the compiled artifacts
scp -r python/tvm/ti_example root@<board>:~/ti_example
scp packaging/ti_dsp/staging-arm64/dist/*.whl root@<board>:.

# On the board
pip install ./ti_tvm-*.whl
cd ~/ti_example
python tvm_example.py --infer --models yamnet --board am62d
```

On beagley-ai, install the `.deb` instead (see [Deploying to the
EVM](#23-running-builds)); it puts the Python API in the system Python, so
there is no wheel to install. Then copy the example and run it with
`--board beagley-ai`.

## 4. Troubleshooting

| Symptom                                   | Cause / fix                                                                               |
| ----------------------------------------- | ----------------------------------------------------------------------------------------- |
| `MISSING: VAR=path`                     | A toolchain/SDK path is wrong; export the variable.                                       |
| `Python package 'build' not found`      | Activate an environment with `build`, set `VENV_BUILD`, or run with `--setup-venv`. |
| `uv not found on PATH`                  | Install uv (section 1.3) and open a new shell.                                            |
| `pyenv-virtualenv plugin not installed` | Install it (`curl https://pyenv.run \| bash`).                                           |
| numpy pin fails on Python 3.10            | The environment is not Python 3.12; recreate it with the setup flags.                     |
| `aarch64-none-linux-gnu-g++ not found`  | Set `ARM64_GCC_PATH`, or set it empty and `CROSS_COMPILE` to the prefix of a toolchain on `PATH` (e.g. `aarch64-linux-gnu-`). |
| `dpkg-deb not found on PATH`            | The beagley-ai board package is a `.deb`; install `dpkg`.                                 |
| Unknown argument `-all`                 | The flag is `--all`.                                                                    |
