# Compile API Reference: `compile_model`

Dev-host API that turns an ONNX or Relax model into a C7x artifact: a
relocatable `lib0.out.c7x_dload` for the board, a `cg_dsp.c7x_host`
host-emulation executable, or both.

**Runs on the dev host, not the board.** It needs an x86 host with the TI C7000
compiler and `cmake`. To run the result on the board, see the [Inference API
Reference](inference-api.md). For a guided walkthrough, see [Getting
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
You never write a `c_static_lib` target string:
`compile_model` builds it for the board (a smaller L2 on `am62d`). `-mmalib=1`
and `-tidl-kernels=0` are added only when the matching options are off/on in
`compile_options`, as described below.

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
| `firmware_manifest` | Firmware `manifest.json`, or the build directory holding it. See [Firmware manifest check](compilation.md#firmware-manifest-check). |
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

- [Compilation](compilation.md): target strings, the firmware manifest check
  and what the build produces
- [Getting Started](getting-started.md#compile_model): the walkthrough,
  including TIDL offload
- [Inference API Reference](inference-api.md): running the resulting artifact
