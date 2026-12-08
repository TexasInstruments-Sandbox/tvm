# TVM Relax + C7x DSP Example

`tvm_example.py` compiles the ONNX models listed in `config.yaml` for the TI
C7x DSP via the Relax pipeline, and runs inference on the resulting
artifacts.

Two devices, named as in `compile_model`:

- `pc` — x86 host emulation (TI Host Emulation library), runs on the build
  machine, no board required. Builds `cg_dsp.c7x_host`.
- `evm` — real board (`j722s`, `beagley-ai` or `am62d`), loaded via DLOAD.
  Builds `lib0.out.c7x_dload`.

`--compile` builds both by default (`--target pc,evm`); `--infer` picks one from
`platform.machine()` (`evm` on aarch64, `pc` otherwise).

## Config

`config.yaml` has a global `compile_options` block and a `models` map, same
shape as the old example's config:

```yaml
# board: j722s         # default; normally set with --board / $BOARD
compile_options:
  mmalib: true         # firmware has MMALIB
  tidl_kernels: true   # firmware has TIDL's standalone kernels; false for beagley-ai

models:
  resnet18:
    path: "./data/models/resnet18.onnx"
    input_name: "input"
    input_shape: [1, 3, 224, 224]
    inputs: "random"
```

- `path`: path to the `.onnx` file (relative to the config file, or absolute).
  If the file is missing and its name is in `MODEL_LIST_DEFAULT`
  (`tvm_utils.py`; currently `yamnet.onnx`), it is downloaded there on first use.
- `inputs`: one entry per frame, as a list or comma-separated string. Each
  entry is `"random"`, a `.npz` (one array per model input, matched by input
  name, else by file order), a `.bin` (all inputs concatenated as raw bytes),
  or a `.npy` (single-input models). An array may hold one frame or stacked
  frames of shape `(N, *input_shape)`; frame *i* uses row *i* (row 0 once the
  rows run out).
- `input_name` / `input_shape`: optional, given together. Input names, shapes
  and dtypes are read from the ONNX file; use these only to pin a dynamic
  dimension of one input.
- `ref_outputs`: directory of reference outputs (default
  `data/ref_outputs/<model_name>/`). See "Reference outputs" below.
- `compile_options`: per-model overrides merged on top of the global block
  — a model can disable MMA offload or enable TIDL offload without affecting
  other models. The merged block is passed
  to `tvm.contrib.c7x.compile_model(compile_options=...)`, which interprets
  every key: `tidl`, `mmalib`, `tidl_kernels`, `profile_layers` and
  `tidl_tools_path` select how the model is built, and every other key (e.g.
  `advanced_options:calibration_frames`) is a TIDL import option. `platform` is
  not a `compile_options` key (see "Boards").
- `board`: optional per-model board, overriding the top-level `board`.

Compilation runs ONNX shape inference first and compiles the inferred copy
(`model-artifacts/<model_name>/model_shaped.onnx`); the source model is not
modified.

### How it calls `compile_model`

`tvm_example.py` is a thin wrapper over `tvm.contrib.c7x.compile.compile_model`
(see `docs-c7x/user-guide/compile-model.md`). All of its arguments are
keyword-only, and the names follow neo-tvm's `compile_model` where they do the
same job:

```python
ok = compile_model(                       # True when every device built
    platform=board,                       # from --board / config / $BOARD
    compile_for_device=["pc", "evm"],     # --target pc / evm / pc,evm
    compile_options=options,              # the merged block from config.yaml
    artifacts_dir="model-artifacts/<model_name>",
    calibration_input_list=calib,         # [{input_name: array}, ...]
    model_path="model-artifacts/<model_name>/model_shaped.onnx",
    input_shape_dict={name: shape, ...},  # every model input
)
```

`--target pc,evm` becomes `["pc", "evm"]`. With both devices, a
failure in one is reported and the other still builds.

### Boards

The board comes from, in order: `--board` (every model), the model's own
`board:`, the top-level `board:`, then `$BOARD`, default `j722s`. It is passed
to `compile_model` as the `platform=` argument, not inside `compile_options`; a
`board` key inside any `compile_options` block is an error. On `am62d`,
TIDL offload needs the AM62A TIDL libraries from `c7x-mma-tidl/build_am62d.sh`.

### Firmware check

Before an `evm` build, the compile library reads the `manifest.json` of
the firmware the module will run on and prints a `WARNING` if the firmware was
built for another board or without something the model needs (TIDL, MMALIB,
TIDL's standalone kernels). The build still runs with the options as given,
since the manifest found may not be the firmware on the board.

`mmalib` and `tidl_kernels` describe the firmware the module will run on.
`config.yaml` sets both to `true` (the j722s/am62d default firmware); set
`tidl_kernels: false` for beagley-ai, or for any firmware built with
`--tidl-kernels OFF`. A key left out of `config.yaml` is taken from the
firmware manifest, else the board default (`tidl_kernels` off on beagley-ai
only, `mmalib` on). It looks in, in order:

1. `$TVM_C7X_FIRMWARE_MANIFEST` (a `manifest.json` or the firmware build
   directory containing it);
2. the manifest bundled in the installed `ti_tvm` wheel;
3. when running from a TVM checkout, the newest
   `src/runtime/ti_dsp/firmware/c7x/dsp/build*/manifest.json` for the board
   (under `$TVM_HOME`, else the checkout `tvm` was imported from).

If you have several firmware builds for one board in a checkout, the newest
is used and a `WARNING` lists the others; set `TVM_C7X_FIRMWARE_MANIFEST` to
the one deployed. With no manifest found the
check is skipped with a warning.

### TIDL offload

Set `tidl: true` in a model's (or the global) `compile_options` to offload
eligible subgraphs (conv/bn/relu/etc.) to TIDL's quantized INT8 MMA kernels
via `tvm.relax.backend.tidl.TIDLOffloadCompiler`, instead of the default
plain float32 `c_static_lib` + `-mmalib=1` path. This requires:

- The TIDL tools directory, which holds `tidl_model_import_relax.so` and the
  tools it runs. The installed wheel includes it (`tvm/data/ti_dsp/tidl`), so
  no environment variable is needed; the compile library does not read
  `C7X_MMA_TIDL_PATH` or `TIDL_RELAX_SO_PATH`. To use a different set, put
  `tidl_tools_path: /path/to/tidl` in `compile_options`. The path is the
  directory that contains `tidl_tools/` (not `tidl_tools/` itself), next to
  `tidl_model_import_relax.so`, `tidl_model_custom_import.so` and, for the
  `pc` device, a `host/` directory of TIDL and MMALIB x86 libraries. See
  "TIDL tools directory" in `docs-c7x/user-guide/compile-model.md` for the full
  file list.
- A TIDL-linked DSP firmware and wheel (`build.sh --board j722s` without
  `--tidl OFF` — TIDL defaults ON). BeagleY-AI firmware has no TIDL.

Calibration uses `advanced_options:calibration_frames` frames (default: the
number of entries in `inputs`), built from `inputs`; a single `inputs` entry is
reused for every frame. Use representative data for better INT8 accuracy, not
`"random"`.

Each calibration frame is a `{input_name: array}` dict, so inputs are matched
by name and multi-input models calibrate correctly. The example builds these
from `inputs` and the input names read from the ONNX file. To skip TIDL for a
run without editing the config, pass `-dt` / `--disable-tidl-offload`.

### Reference outputs

After inference, frame 0 is compared with
`<ref_outputs>/<model_name>_<output_name>.bin` (float32) when that file
exists, and NMSE and max/mean absolute difference are printed. Missing
references are reported and skipped. The bundled `yamnet` example ships its
input (`data/inputs/yamnet_input.npz`) and reference output.

## Requirements

Besides the TVM wheel, the example needs the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

`pyyaml` reads `config.yaml`; `onnx` runs shape inference and reads model
inputs/outputs at compile time. On the board only `pyyaml` is needed, since
`--infer` uses the `model_io.json` written at compile time.

## Workflow

Compilation and inference run in different places, so they're separate modes:

### 1. Compile (x86 host only)

Requires the TVM wheel (or a source tree) with the C7x cross-toolchain
available (see `docs-c7x/user-guide/getting-started.md`), `cmake` on `PATH`,
and `TI_CGT_C7000_PATH` set:

```bash
python tvm_example.py --compile
# or restrict to specific models:
python tvm_example.py --compile --models resnet18
```

This produces, per model, under `model-artifacts/<model_name>/`:
- `cg_dsp.c7x_host` — x86 host-emulation executable.
- `lib0.out.c7x_dload` — DLOAD-relocatable C7x module for the real board.
- `model_io.json` — cached ONNX input/output names, shapes, and dtypes
  (so `--infer` doesn't need `onnx` installed on-device).

### 2. Copy to the board (for `evm`)

```bash
scp model-artifacts/<model_name>/lib0.out.c7x_dload <board>:/tmp/
```

### 3. Infer

On the build host (runs the `pc` host-emulation path):

```bash
python tvm_example.py --infer
```

On the board (runs the `evm` path via `tvm.contrib.c7x`; requires
`libc7x_arm_runtime.so` — either the `ti_tvm` (aarch64) wheel, or a full
TVM checkout):

```bash
python tvm_example.py --infer
```

Inference runs every frame in `inputs`, reports the average cycles (board) or
wall-clock time (host), and saves outputs as
`outputs/<model_name>/python/frame_<i>_<output_name>.bin`.

## CLI flags

```
-c, --compile              Compile model(s)
-i, --infer                Run inference using existing artifacts (default)
-x, --config PATH          Config YAML (default: <script_dir>/config.yaml)
-m, --models NAME [NAME..] Only run these model keys from the config
-a, --artifacts-path PATH  Base dir for compiled artifacts (default: ./model-artifacts)
-o, --output-path PATH     Base dir for inference outputs (default: ./outputs)
--board {j722s,beagley-ai,am62d}  Board to compile for (default: $BOARD, else j722s)
--target pc|evm|pc,evm     Device(s) to compile for (default: pc,evm)
-dt, --disable-tidl-offload  Force tidl=false for every model, overriding config.yaml
-dm, --disable-mmalib      Force mmalib=false for every model, overriding config.yaml
-v, --verbose               Print extra debug info
```

## Notes

- No image pre/post-processing is included — models are treated generically
  (raw tensor in, raw tensor out). See
  `tests/ti-dsp-runtime/examples/run_resnet18_classification.py` and
  `run_yolo26_detection.py` for fuller end-to-end examples with image
  handling, PyTorch/PT2E quantization, and automated board deployment.
- `--compile` requires `onnx`, `cmake`, and the C7x cross-toolchain.
  `--infer` on `evm` has no extra Python dependencies beyond `tvm` and
  `numpy`; `--infer` on `pc` additionally needs the `cg_dsp` build
  tree to be reachable (same host that compiled it).
