# Compiling with `compile_model`

`tvm.contrib.c7x.compile_model` turns an ONNX model, or a Relax `IRModule`,
into a C7x artifact in one call: a relocatable `lib0.out.c7x_dload` for the
board, a `cg_dsp.c7x_host` host-emulation executable, or both. It builds the
target string for the board, optionally offloads subgraphs to TIDL, and runs
the native build. For the lower-level route it wraps, and for which one to use,
see [Compiling a Model](compilation.md).

**Runs on the dev host, not the board.** It needs an x86 host with the TI C7000
compiler and `cmake`. To run the result on the board, see [Running a Model on
the Board](running-on-board.md#running-a-compile_model-artifact). For a guided walkthrough, see [Getting
Started](getting-started.md#compile_model).

**Prerequisites:**

- `TI_CGT_C7000_PATH` set to the TI C7000 compiler (`compile_model` raises
  `EnvironmentError` if it is unset or `cmake` is not on `PATH`)
- With `compile_options["tidl"]` true, the TIDL tools directory. The wheel
  includes it, so no environment variable is needed (see
  [TIDL tools directory](#tidl-tools-directory) to use another one)
- The `ti_tvm` (x86) wheel, or a source tree with `PYTHONPATH` set (see
  [Getting Started](getting-started.md)). Both devices build from the
  installed wheel.
- `onnx`, for `model_path`. It is not a dependency of the wheel; install it
  with `pip install onnx`.

---

## Usage

```python
from tvm.contrib.c7x import compile_model

ok = compile_model(
    platform="j722s",                        # j722s | beagley-ai | am62d
    compile_for_device=["evm"],              # "pc" | "evm" | ["pc", "evm"] | "pc,evm"
    compile_options={},                      # build settings and TIDL options
    artifacts_dir="artifacts/resnet18",
    model_path="resnet18.onnx",
    input_shape_dict={"input.1": [1, 3, 224, 224]},
)
print(ok)                    # True; artifacts/resnet18/lib0.out.c7x_dload
```

`from tvm.contrib.c7x.compile import compile_model` is equivalent. Every
argument is keyword-only. `platform`, `compile_for_device`, `compile_options`,
`artifacts_dir` and a model source are required, as in neo-tvm: either
`model_path` with `input_shape_dict`, or `mod` with `params`.
`calibration_input_list` is required only when `compile_options["tidl"]` is true.
You never write a `c_static_lib` target string: `compile_model` builds it for
the board, as described in [Target string](#target-string).

## Signature

```python
compile_model(
    *,
    platform,
    compile_for_device,
    compile_options,
    artifacts_dir,
    calibration_input_list=None,
    model_path=None,
    input_shape_dict=None,
    mod=None,
    params=None,
    firmware_manifest=None,
    keep_generated=True,
) -> bool
```

| Parameter | Meaning |
|-----------|---------|
| `platform` | `j722s`, `beagley-ai` or `am62d`; any other value raises `ValueError`. Required. |
| `compile_for_device` | Where the result runs: `"pc"` (x86 host emulation, builds `cg_dsp.c7x_host`), `"evm"` (the board, builds `lib0.out.c7x_dload`), or both as `["pc", "evm"]` or `"pc,evm"`. See [Devices](#devices). |
| `compile_options` | Build settings and TIDL import options; pass `{}` for the defaults. See [`compile_options`](#compile_options). |
| `artifacts_dir` | Receives the artifacts (see [Output layout](#output-layout)). |
| `calibration_input_list` | List of per-frame dicts `{input_name: array}`, as in neo-tvm; a single dict is one frame. See [Calibration data](#calibration-data). Required when `compile_options["tidl"]` is true, ignored otherwise. |
| `model_path` | Path to an `.onnx` file. Give this (with `input_shape_dict`) or `mod`, not both. |
| `input_shape_dict` | `{input_name: shape}` with a static shape for every runtime input of the ONNX model. Required with `model_path`, ignored with `mod`. See [Input shapes](#input-shapes). |
| `mod` | A Relax `IRModule` instead of an ONNX file. See [Relax modules](#relax-modules). |
| `params` | `{name: array}` weights to bind into `mod`. Only with `mod`. |
| `firmware_manifest` | Firmware `manifest.json`, or the build directory holding it. See [Firmware manifest check](#firmware-manifest-check). |
| `keep_generated` | Keep `generated_<target>/` (the generated C sources) after the build. Default `True`. |

### Devices

`compile_for_device` takes one or more device names, as a list or a
comma-separated string. Unknown or empty values raise `ValueError`.

| Device | Builds | Artifact |
|--------|--------|----------|
| `pc` | x86 host emulation | `cg_dsp.c7x_host` |
| `evm` | the board, loaded through DLOAD | `lib0.out.c7x_dload` |

With both devices the TIDL import and calibration run once and each device is
built from the result. A failure in one device is printed and the other still
builds, but the call then returns `False`.

### `compile_options`

`compile_options` takes a block as written in a config file. These keys select
how the model is built:

| Key | Meaning |
|-----|---------|
| `tidl` | Offload eligible subgraphs to TIDL. Default off. Needs `calibration_input_list`. |
| `mmalib` | Append `-mmalib=1`. Default: off. |
| `tidl_kernels` | Whether the firmware exports TIDL's standalone kernels (`c7x_dload` only). Default: off, which adds `-tidl-kernels=0`. Set `True` for firmware built with `--tidl-kernels ON`. |
| `profile_layers` | Build with `-profile-layers` for per-layer DSP cycle profiling. Default off. |
| `tidl_tools_path` | Staged TIDL tools directory (the one that contains `tidl_tools/`), used only when `tidl` is on. Default: auto-detected, which is the copy packaged in `tvm`. See [TIDL tools directory](#tidl-tools-directory) for its structure. |

Every other key is passed to TIDL (`TIDL_relaxInit`) as an import option,
for example `tensor_bits` or `advanced_options:calibration_iterations`. `platform` is not a
`compile_options` key: pass it as the `platform` argument, and `compile_model`
raises `ValueError` if it finds it in the dict.

`advanced_options:calibration_frames` also sets how many `calibration_input_list`
frames are used. A single frame is repeated that many times, and a larger count
than the frames given is an error.

### Calibration data

`calibration_input_list` holds one dict per calibration frame, mapping each
model input name to its array:

```python
calibration_input_list = [
    {"a": frame0_a, "b": frame0_b},    # a model with two inputs
    {"a": frame1_a, "b": frame1_b},
]
```

Inputs are matched by name, so the key order inside a dict does not matter.
Every frame must name every runtime input of the model (weights are not
inputs), and a name that is not a model input raises `ValueError`, as does a
frame that is not a dict. Arrays are numpy arrays or TVM tensors.

### Relax modules

Pass a `tvm.IRModule` as `mod` to skip the ONNX import. It must have a
function named `main` (rename the entry point with
`with_attr("global_symbol", "main")` if your frontend named it otherwise), and
every weight of `main` must be bound as a constant by the time it is compiled.
Give the weights as `params`, or bind them yourself first:

```python
mod = tvm.IRModule({"main": mod["forward"].with_attr("global_symbol", "main")})
compile_model(..., mod=mod, params={"conv.weight": weight_array})   # name -> numpy/tvm array
```

`params` are bound with `relax.transform.BindParams("main", params)`. Keys are
parameter names; a name that is not an unbound parameter of `main` raises
`ValueError`. Values are numpy arrays or TVM tensors.

`compile_model` checks this up front. A `main` with params beyond its runtime
inputs (an unbound weight left over) raises `ValueError` naming them, instead of
building a module that expects the weight as an extra input at run time.
`input_shape_dict` is ignored with `mod`, and `params` is rejected with
`model_path` because an ONNX file carries its own weights. Giving both
`model_path` and `mod`, or neither, raises `ValueError`.

### PyTorch models

`compile_model` has no PyTorch import of its own, and it does not quantize. To
compile a PyTorch model with it, import the model to Relax yourself and pass
the result as `mod`, with its weights as `params`:

```python
import torch
from tvm.relax.frontend import detach_params
from tvm.relax.frontend.torch import from_exported_program

exported = torch.export.export(model.eval(), example_args)
mod = from_exported_program(exported, keep_params_as_input=True)
mod, params = detach_params(mod)
names = [p.name for p in mod["main"].params[mod["main"].attrs["num_input"]:]]

ok = compile_model(..., mod=mod, params=dict(zip(names, params["main"])))
```

`keep_params_as_input=True` is required: it is what sets `num_input`, the
number of runtime inputs, and the DSP entry point cannot be built without it.

A model compiled this way stays float32 unless it was quantized before export.
For MMALIB offload of a quantized model, quantize it with PT2E first (see
[Quantization](quantization.md)), then export and import the converted model as
above and pass `mmalib: True`. The examples and test suites do this through the
[`relax.build` path](compile-relax-build.md) instead.

### Target string

`compile_model` builds the `c_static_lib` target string from the board and
`compile_options`. With the defaults (`mmalib` and `tidl_kernels` off), it is:

| Board | `evm` (`c7x_dload`) | `pc` (`c7x_host`) |
|-------|---------------------|-------------------|
| `j722s` | `c_static_lib -mcpu=c7x -use-cpp-api=1 -tidl-kernels=0` | `c_static_lib -mcpu=c7x -use-cpp-api=1` |
| `beagley-ai` | `c_static_lib -mcpu=c7x -use-cpp-api=1 -tidl-kernels=0` | `c_static_lib -mcpu=c7x -use-cpp-api=1` |
| `am62d` | `c_static_lib -mcpu=c7x -use-cpp-api=1 -tidl-kernels=0 -l2-sram-size=245760` | `c_static_lib -mcpu=c7x -use-cpp-api=1 -l2-sram-size=245760` |

`mmalib: True` adds `-mmalib=1`, `tidl_kernels: True` drops `-tidl-kernels=0`,
`profile_layers: True` adds `-profile-layers`, and TIDL offload adds
`-tidl-runtime=1`. `am62d` always gets the smaller L2 scratch size. See the
[Target Attributes Reference](compile-relax-build.md#target-attributes-reference)
for what each attribute does.

### Input shapes

For ONNX models, `input_shape_dict` maps each runtime input name to a static
shape, as in neo-tvm. It must name every input of the model (weights are not
inputs) and nothing else. An empty dict, a name that is not a model input, or an
input left out raises `ValueError` listing the model's inputs. `mod` ignores `input_shape_dict`.

## TIDL tools directory

With `tidl` on, compiling reads prebuilt TIDL files from one directory. The
default is the copy in the wheel (`tvm/data/ti_dsp/tidl`), so a wheel install
needs nothing. To use another set, put `tidl_tools_path` in `compile_options`:

```python
compile_options={"tidl": True, "tidl_tools_path": "/path/to/tidl"}
```

The path must be the directory that **contains** `tidl_tools/`, not
`tidl_tools/` itself. `~` and relative paths are accepted. Its structure:

```
<tidl_tools_path>/
  tidl_model_import_relax.so      partition and import
  tidl_model_custom_import.so     loaded by the one above
  tidl_tools/
    PC_dsp_test_dl_algo.out       calibration
    ti_cnnperfsim.out             network compiler
    device_config.cfg             L2/MSMC sizes
    tidl_graphVisualiser.out
  host/                           only for compile_for_device "pc"
    libtidl_api_host.a            TIDL glue for host emulation
    libtidl_algo.a  libtidl_ref.a  libtidl_priv.a  libtidl_kernels.a
    libtidl_avx_kernels.a  libtidl_custom.a
    libmmalib_x86_64.a  libmmalib_cn_x86_64.a  libcommon_x86_64.a
    libperfEst_x86_64.a           am62d only
```

Everything in it must come from one TIDL build; mixing files from different
builds is not detected. `packaging/ti_dsp/stage_tidl_tools.sh` assembles this
layout. See the [TIDL tools
directory](../contributor-guide/backend/tidl-integration.md#tidl-tools-directory)
section for the staging command.

**What is checked, and what a problem looks like**

| Missing | When it is found | Result |
|---------|------------------|--------|
| Any of the six files above `host/` (or the wrong directory level) | Before anything is built | `RuntimeError` whose message ends `Underlying error: ... is missing: <files>`; the cause is a `FileNotFoundError` |
| `host/libtidl_api_host.a` | When the `pc` build starts | Printed as `Build failed for c7x_host: FileNotFoundError ... is missing: host/libtidl_api_host.a`; the call returns `False` |
| Any other `host/` library | When CMake configures the `pc` build | `Build failed for c7x_host: RuntimeError: CMake configuration failed`; the call returns `False`, and the missing library is named in `build_c7x_host/cmake.log` |

`host/` is not needed for `evm` builds, so a directory without it still works
for `c7x_dload`, and the `evm` build is unaffected when the `pc` one fails. A
configured directory never falls back to the packaged copy.

- There is no environment variable for this, because TIDL files from different
  builds must not be mixed. The import library loads once per process, so a
  second, different `tidl_tools_path` in the same process is an error.
- A neo-tvm `TIDL_TOOLS_PATH` directory cannot be reused as is: its import
  library is `tidl_model_import_relay.so`, and this flow needs
  `tidl_model_import_relax.so` and the layout above.

## Firmware manifest check

A `c7x_dload` module only runs on firmware that exports every symbol it
calls, and DLOAD does not reject an unresolved call (the DSP jumps to address
0). So `compile_model` checks a `c7x_dload` build
against the firmware's `manifest.json`, written by the firmware build, before
building anything. It prints a warning if the firmware was built for a
different board, or if `tidl`, `mmalib` or `tidl_kernels` is requested and the
firmware was built without it, and still builds with the options as given:
the manifest it finds may not be the firmware actually on the board (see
below), so a mismatch is not treated as fatal. Options left unset (`mmalib`, `tidl_kernels`)
are not taken from the manifest: they default to off, so pass `mmalib` and
`tidl_kernels` in `compile_options` to match the firmware.

The manifest is looked up in this order:

1. the `firmware_manifest=` argument, else `$TVM_C7X_FIRMWARE_MANIFEST` (a
   `manifest.json`, or the firmware build directory that contains it);
2. `tvm/data/ti_dsp/firmware/manifest.json`, bundled in the compile wheel;
3. in a source tree, `src/runtime/ti_dsp/firmware/c7x/dsp/build*/manifest.json`
   for the requested board, under `$TVM_HOME` or else the checkout `tvm` was
   imported from. If several builds match, the newest is used and a warning
   lists the others; set the argument or the environment variable to choose
   the one deployed.

If no manifest is found, the check is skipped with a warning. Either way,
`mmalib` and `tidl_kernels` stay off unless set in `compile_options`.
`c7x_host` builds link their own runtime and are not checked.
The warning printed during `compile_model` names the manifest that was used.

## Return value

`compile_model` returns a `bool`, as neo-tvm's does: `True` if every requested
device was built, `False` if any failed. The failure is printed (the device and
the exception), and the artifacts of devices that did build stay in
`artifacts_dir`. To find them, see [Output layout](#output-layout): each device
writes a fixed file name.

The final summary line says which devices built and which failed:

```
Compilation finished: built=['evm'] failed=['pc']
```

## Output layout

Per built device, `artifacts_dir` holds:

| Path | Contents |
|------|----------|
| `lib0.out.c7x_dload` / `cg_dsp.c7x_host` | The final artifact. |
| `build_<target>/` | Raw cmake output (`lib0.out` / `cg_dsp`). |
| `generated_<target>/` | `lib0.c`, `weights.bin` and bridge sources (unless `keep_generated=False`). |
| `tidl_artifacts/` | TIDL import output, with `tidl` on only. |

Each call deletes the previous run's `generated_*`, `build_*`, `tidl_artifacts/`
and final artifact files in `artifacts_dir`. Other top-level files are kept.

## Errors

- `ValueError` for bad arguments (unknown board, an unknown or empty
  `compile_for_device`, a missing `calibration_input_list` with `tidl` on, or
  `platform` or `board` inside `compile_options`). Omitting a required argument raises
  `TypeError`.
- `EnvironmentError` for a missing toolchain.

A build that fails (a compiler error, a missing file) is **not** raised: the
call returns `False` and prints the error. With both devices, a failure in one
does not stop the other, so always check the return value.

## Related

- [Compiling a Model](compilation.md): choosing between `compile_model` and
  the lower-level `relax.build` path
- [Compiling with `relax.build`](compile-relax-build.md): the target
  attributes, and what the build produces
- [Getting Started](getting-started.md#compile_model): the walkthrough,
  including TIDL offload
- [Inference API Reference](inference-api.md): running the resulting artifact
