# TIDL Integration

Offloading Relax subgraphs to TI Deep Learning (TIDL) on the C7x MMA
accelerator, via the `TIDLOffloadCompiler` pipeline in
`python/tvm/relax/backend/tidl/`. Non-offloaded ops remain in TVM and
execute as generated C code on the C7x scalar pipeline.

> **J722S and AM62D only.** TIDL subgraph offload requires firmware built
> with `--tidl ON` (the `j722s-evm`/AM67A default, which also forces
> `--mmalib ON`, as does `am62d`, see below). BeagleY-AI firmware is always
> built `--tidl OFF --mmalib ON` — no TIDL offload path exists on that board. See
> [MMALIB Integration](mmalib-integration.md#firmware-decoupling-mmalib-from-tidl)
> for the firmware-side `USE_TIDL_IMPORT`/`USE_TIDL_KERNELS`/`USE_TI_MMALIB`
> split, and pass `-tidl-kernels=0` when compiling for BeagleY-AI regardless
> of whether a given model uses TIDL subgraph offload at all (it also
> controls whether `max_pool2d` targets the TIDL-backed kernel). AM62D
> firmware links the TIDL kernels without subgraph offload, so it needs no
> `-tidl-kernels=0`.

Target string: `c_static_lib -mcpu=c7x` (TIDL artifacts are embedded and
`-tidl-runtime=1` is applied automatically by `TIDLOffloadCompiler.build()`
whenever a model actually produces TIDL subgraphs).

## AM62D

On `--board am62d` (C7504) the same flow applies with AM62A-flavoured TIDL
libraries and the C7504 MMALIB:

- Build the TIDL libs with `build_j722s.sh --soc am62a` in c7x-mma-tidl
  (`TARGET_SOC=AM62A`; it skips the importer and other host tools unless
  `BUILD_HOST_TOOLS=1`), then build the firmware with
  `firmware/c7x/dsp/build.sh --board am62d` (`--tidl ON` is the default; it
  needs `C7X_MMA_TIDL_PATH`). Stage the [TIDL tools directory](#tidl-tools-directory)
  for AM62D with `build_runtime.sh tidl-tools --board am62d` (which
  `build_tvm.sh --board am62d` runs for you); it uses the AM62A TIDL PC
  libraries and the C7504 MMALIB. Alternatively, pass a `tidl_tools_dir`
  staged from an AM62A c7x-mma-tidl build.
- `TIDLOffloadCompiler` takes the board from `config["board"]` (`j722s-evm`,
  `beagley-ai` or `am62d`; default `j722s-evm`) and maps it to a device
  (`j722s` or `am62d`). The `c_static_lib` target only knows the device: the
  default target gets `-device=<device>`, an explicit target's `-device=` wins,
  and `-device=am62d` defaults `l2-sram-size` to 1 MB (the L2 MAIN bank the
  firmware gives generated code as scratch). The AM62D toolchain
  and PC libs follow from the device. The dynmod build needs no SDK: the TIDL
  wrapper is in the firmware (see [Firmware-side wrapper](#firmware-side-wrapper)).
- TIDL's "L2" is the 240 KB L2 AUX bank and its "L3" the 1 MB L2 MAIN bank,
  the same assignment as on J722S (see [On-chip memory](#on-chip-memory)).
  TVM's generated-code L2 scratch also uses the MAIN bank, and the TVM fast
  pool the AUX bank; each use lasts one kernel, as on J722S.
- Verified on an AM62D EVM: MobileNetV2 (`test_tidl_mv2_e2e.py -k correctness
  --board am62d --dsp-mode=c7x_dload --tidl-kernels=1`; without the flag the
  harness assumes the default `--tidl OFF` AM62D firmware). On hardware the top two classes swap,
  which the test records as an xfail near-tie (`mean_diff` still checked).
  Other tidl-tests have not been run on AM62D yet.
- Use per-board work directories; a CMake cache reused across boards keeps the
  other board's SDK path and flags.

## Files

| File | Purpose |
|------|---------|
| `python/tvm/relax/backend/tidl/tidl.py` | `TIDLOffloadCompiler`: partition, import, lower, bridge generation, build |
| `python/tvm/relax/backend/tidl/patterns.py` | TIDL `FusionPattern` definitions (74 patterns); structure only, no constraint logic |
| `python/tvm/relax/backend/tidl/_gate.py` | The eligibility gate: rebuilds the composite for each match and asks `TIDL_relaxAllowNode` in `tidl_model_import_relax.so` |
| `python/tvm/relax/backend/tidl/README.md` | Full pattern/constraint reference and pipeline architecture (source of truth for this page) |
| `src/runtime/ti_dsp/tidl/tidl_api.{c,h}` | TIDL lifecycle (`init/process/free_tidl_subgraph`), compiled into the firmware and exported to DLOAD modules; compiled into the executable for `c7x_host` |
| `python/tvm/relax/backend/tidl/output_info.py` | Asks the import library (`TIDL_relaxGetOutputInfo`) what TIDL writes per output, for output sizing and the dtype fix-up |
| `src/runtime/ti_dsp/tidl/tidl_api_mem.{c,h}` | `appMemAlloc`/`appMemFree` routed to the TVM DDR heap |
| `src/runtime/ti_dsp/tidl/ti_mem_manager.{c,h}` | Bump allocator for L1/L2/L3 SRAM pools used by TIDL |
| `src/runtime/ti_dsp/tidl/tidl_host_stubs.c` | x86 stubs for firmware-provided symbols, `c7x_host` builds only |
| `src/runtime/ti_dsp/tidl/README.md` | Runtime-side TIDL lifecycle, UDMA sharing, memory pools, known issues |
| `tests/ti-dsp-runtime/tidl-tests/` | Partition, codegen, import, and hardware test suites |

## Pipeline

```
Relax IR (conv2d, relu, pool, softmax, ...)
    |
    v
partition()        FuseOpsByPattern (TIDL patterns) -> MergeCompositeFunctions
    |               into Codegen="tidl" subgraph functions
    v
tidl_import()       Loads tidl_model_import_relax.so; per subgraph:
    |               ImportInit -> ImportNode -> Link -> Optimize -> PostProcess
    |               Produces net.bin + params_1.bin artifacts on disk
    v
lower_tidl()        Replace Codegen="tidl" functions with TIR PrimFunc stubs;
    |               each stub emits call_extern("tidl_subgraph_N_process", ...)
    v
_fix_output_dtype_  Compares each subgraph's actual output element type/
  mismatches()      scale/zero-point (read from params_1.bin) against what
    |               its TIR stub declares. On mismatch, re-declares the
    |               stub's output buffer and the call_tir result with
    |               TIDL's real dtype (so the storage matches the bytes
    |               TIDL writes, e.g. 1 byte per argmax index) and inserts
    |               a dequant/cast in @main. No-op if nothing mismatches.
    v
generate_bridge()   Generate tidl_bridge.c/h resolving the extern calls
  + relax.build()    c_static_lib codegen emits lib0.c + weights.bin.
    |               relax.build()'s finalize passes also run
    |               PadTIDLOutputStorage here, growing an output's
    |               allocated storage to cover TIDL's write-past-the-
    |               tensor padding channels (no-op for non-TIDL builds).
    v
_build_dynmod()     TI C7x cross-compile; embeds TIDL artifacts as .rodata;
    |               links the bridge, which imports init/process/
    |               free_tidl_subgraph from the firmware
    v
lib0.out  --DLOAD-->  AM67A (J722S): TIDL int8 on MMA + TVM float32 on scalar C7x
```

`TIDLOffloadCompiler.build(mod, params=params)` runs the whole pipeline in
one call; `build(exec_mode="c7x_host")` builds an x86-64 host-emulation
executable instead of a DLOAD module, using the PC TIDL reference
libraries, for pipeline validation without hardware. Individual stages
are available for step-by-step debugging — see the README linked above
for both usage styles.

### Entry point: `compile_model`

Most users do not call `TIDLOffloadCompiler` directly. The supported entry
point is `tvm.contrib.c7x.compile.compile_model` (shipped in the
`ti_tvm` (x86) wheel), which wraps the whole flow:

```python
from tvm.contrib.c7x import compile_model

ok = compile_model(
    platform="am62d",
    compile_for_device=["pc", "evm"],   # pc = c7x_host, evm = c7x_dload
    compile_options={"tidl": True},
    artifacts_dir="model-artifacts/model",
    calibration_input_list=calib_frames,    # [{input_name: array}, ...]; required with tidl
    model_path="model.onnx",
    input_shape_dict={"input": [1, 3, 224, 224]},
)
# ok is True when both built:
#   model-artifacts/model/lib0.out.c7x_dload   (evm)
#   model-artifacts/model/cg_dsp.c7x_host      (pc)
```

What it does, relative to the [pipeline](#pipeline) above:

- Loads the ONNX model into Relax with its weights bound as constants. A Relax
  `mod` must end up with its weights bound (already, or through `params`); one
  whose `main` still takes weight params is rejected with a `ValueError`.
- Runs the TIDL pre-step once, `TIDLOffloadCompiler.compile()` (partition,
  import, calibrate, lower), and shares the result across targets. With both
  devices the import and calibration are not repeated.
- Builds each target from that module: `build_c_sources` (the single
  `relax.build` call, which also generates the bridge), then `build_dynmod`
  (`lib0.out`) for `c7x_dload` or `build_c7x_host` (`cg_dsp`) for `c7x_host`,
  and copies the result to `artifacts_dir` as `lib0.out.c7x_dload` /
  `cg_dsp.c7x_host`.
- Constructs the target string in `make_target_string`, the one place that
  holds the per-board flags:

  | Flag | Applied when |
  |------|--------------|
  | `-use-cpp-api=1` | `c7x_dload`; `c7x_host` only for non-TIDL builds |
  | `-tidl-kernels=0` | `c7x_dload` on `beagley-ai` and `am62d` |
  | `-l2-sram-size=245760` | `am62d` (240 KB) |
  | `-mmalib=1` | the `mmalib` argument; `make_target_string` defaults on, `compile_model` defaults off |
  | `-tidl-runtime=1` | TIDL artifacts exist |

- Uses `compile_options["tidl_tools_path"]` (default: auto-detected, the
  packaged tools directory) and the remaining `compile_options` keys (forwarded to `TIDL_relaxInit`); see
  [TIDL tools directory](#tidl-tools-directory).

**Failure model.** Targets are built independently. A failure in one is
printed and does not stop the other; `compile_model` then returns `False`
(it also returns `False` when every device failed, rather than raising). A missing toolchain (`TI_CGT_C7000_PATH`, `cmake`)
or bad arguments (unknown board or device, `tidl` on without `calibration_input_list`)
raise `EnvironmentError` / `ValueError` before anything is built.

Use `TIDLOffloadCompiler` directly when you need stage-by-stage access (for
example to inspect the partitioned module); `compile_model` is the same
pipeline with the build steps and board flags filled in.

Batch normalization is not partitioned as its own pattern: `prepare()`
runs `FoldBatchnormToConv2D` + `FoldConstant` first, algebraically folding
inference-mode BN parameters into the preceding conv2d's weight/bias so
the existing `conv2d_bias_relu`-style patterns match directly.

## How offload eligibility is decided

Eligibility is decided in exactly one place, `TIDL_relaxAllowNode` in
`tidl_model_import_relax.so`. The Python patterns match structure only; every
pattern's check (`_gate.tidl_gate(name)`) rebuilds the composite function that
`FuseOpsByPattern` would create, wraps it in the synthetic call the importer
uses, and asks the library. The rules themselves are in the C++ Relax parsers
(`tidlParseRelax/`, mostly `tidl_parse_relax_declines.cpp`) plus TIDL's shared
`tidlAllowlistingConstraints/`. Consequences for contributors:

- To change what is offloaded, change the C++ and rebuild the `.so`
  (`c7x-mma-tidl/build_j722s.sh`). Do not add Python constraint logic.
- `partition()` needs the `.so` and fails with a clear error without it.
  Tests that only check pattern structure set
  `config["allow_fn"] = lambda call: 1`.
- Why an op stayed on TVM: `_gate.recording()` returns a `GateResult` per
  match with `.verdict` and `.reason` (the library's message, plus
  `[constraint: ...]` when a TIDL constraint fired).
- `TIDL_relaxDescribeNode(call)` returns what the parser populated (dims,
  dtypes, axis, strides, pad, slice points) for testing accepted ops.
- Deny lists by layer name use `<pattern>:<root variable name in the input IR>`.

Rules are tested by a decline table (`test_tidl_declines.py`), a constraint
coverage gate against TIDL's own constraint headers
(`test_tidl_constraint_coverage.py`), partition snapshots
(`test_tidl_partition_snapshot.py`), and numeric hardware checks of accepted
configurations (`test_tidl_declines_hw.py`).

## Supported Operations

74 patterns across these categories (exact op list and per-pattern
constraints in `python/tvm/relax/backend/tidl/README.md`):

| Category | Ops |
|----------|-----|
| Convolution | `conv2d` (plain, +bias, +relu, +clip, and combinations — 6 patterns); `conv2d_transpose` (plain and +bias — 2 patterns) |
| Pooling | `max_pool2d`, `avg_pool2d` |
| Reduction | `mean` (spatial axes only), `sum` (single axis), `reduce_max`/`reduce_min` (axis=HEIGHT only), `argmax`/`argmin` (axis=channel, `keepdims=True` only) |
| Activations | `relu`, `sigmoid`, `tanh`, `clip` (incl. relu6), `leakyrelu`, `prelu`, `elu`, `hard_sigmoid`, `hard_swish`, `mish` |
| Element-wise | `add`, `multiply`, `subtract`, `divide`, `maximum`, `minimum` (4-D inputs only) |
| Linear | `matmul`, `matmul` + bias (FC) |
| Attention | `softmax` |
| Shape/layout | `reshape`, `flatten`, `squeeze`, `expand_dims`, `strided_slice`, `permute_dims`, `concat` |
| Normalization | `layer_norm`, `instance_norm` |
| Data type/padding | `astype` (cast), `nn.pad` (constant zero-padding) |
| Advanced | `image.resize2d`, `take`, `topk`, `split`, `nn.pixel_shuffle` (depth-to-space), `broadcast_to` (expand), `scatter_elements`, `scatter_nd` |
| Math/unary | `abs`, `sqrt`, `power`, `exp`, `log`, `erf`, `floor`, `negative`, `sin`/`cos`/`tan`, `sinh`/`cosh`, `asin`/`acos`/`atan`/`asinh` |
| Quantization (stubs) | `quantize`, `dequantize` |

`image.grid_sample` is offloaded only with a constant grid: the importer transposes the
0.27 grid layout `[N,2,H,W]` into TIDL's `[N,H,W,2]`. A variable grid runs on the TVM lowering.

Ops not in this list stay on the TVM scalar path automatically — nothing
needs to be excluded explicitly.

## Configuration

`TIDLOffloadCompiler(config={...})` accepts:

| Key | Default | Description |
|-----|---------|--------------|
| `artifacts_dir` | per-process temp dir, removed at exit | Output directory for TIDL binaries; set it to keep them |
| `tidl_tools_dir` | the packaged one, `tvm/data/ti_dsp/tidl` | [TIDL tools directory](#tidl-tools-directory) to use instead of the packaged one. The old `tidl_tools_path` key is rejected |
| `calibration_inputs` | **required** | List of per-frame numpy arrays (one `(1,C,H,W)` array per calibration image). Random calibration data is rejected: TIDL derives int8 quantization scales from the statistics of these inputs, so unrepresentative data produces wrong scales and wrong classification results downstream |
| `num_calibration_frames` | 1 | Number of calibration iterations |
| `skip_failing_subgraphs` | `False` | Fall back to TVM instead of raising when a subgraph fails TIDL's own network-compiler/post-processing step |
| `max_subgraphs` | `None` (unlimited) | Cap the number of subgraphs offloaded to TIDL, keeping the top-N by estimated FLOPs |

Calibration uses real intermediate activations per subgraph, not just at
the model's inputs: the compiler augments the partitioned module to also
emit each TIDL subgraph's *inputs* as extra outputs, runs that module on
CPU with the calibration frames, and feeds the collected activations into
TIDL's own calibration step for that specific subgraph. This matters for
subgraphs that aren't the first one in the model — their inputs are
post-activation feature maps, not raw pixel values, so calibrating them
with the wrong distribution produces wrong int8 scales.

## Firmware Integration

TIDL's algorithm libraries are linked into the **firmware**, not the
model module (same split as MMALIB's L2 DMA prefetch — see
[MMALIB Integration](mmalib-integration.md)). The firmware exports the
shared resources a loaded module needs via the DLOAD symbol table
(TIDL function table, DDR heap allocation, the UDMA driver handle, L1/L2
SRAM pools, cache writeback). TIDL and TVM's own DMA tiling share one
UDMA driver instance, initialized once at firmware boot.

### On-chip memory

`tidl_support_init()` (`firmware/c7x/dsp/src/tidl_support.c`) hands TIDL's
allocator three regions, following the vision_apps layout
(`app_cfg_c7x_1.h`) on both SoCs:

| TIDL region | Bank | J722S | AM62D |
|-------------|------|-------|-------|
| L1 | L2 AUX as L1, `0x7F03C000` | 16 KB | 16 KB |
| L2 | L2 AUX, `0x7F000000` | 224 KB (`L2MEMSIZE_KB` in `j722s_config.cfg`) | 240 KB |
| L3 | L2 MAIN, `0x7E000000` | 1.25 MB | 1 MB |

Both banks are shared with TVM. That is safe for the generated-code L2
scratch in MAIN (`tvm_l2_alloc`), which is reset at the start of every
kernel and never lives across a TIDL call. It is not safe for the runtime's
fast pool in AUX, where storage of 32 KB or less normally goes: storage
outlives a single op, so a small tensor produced before a TIDL subgraph and
read after it would be overwritten by TIDL's scratch. When the firmware loads
a module that exports `tidl_bridge_cleanup`, it calls
`TVMDSPStorageSetFastPoolEnabled(0)` so all of that module's storage goes to
DDR, and turns the fast pool back on at unload. Modules without TIDL keep
using it.

Each TIDL subgraph goes through the standard lifecycle at runtime
(alloc → init → activate → process → deactivate, freed at module unload)
— see `src/runtime/ti_dsp/tidl/README.md` for the exact call sequence.
`tidl_bridge_cleanup()` releases every TIDL instance's handle, DMA
channels, and memory records before `dyn_loader_unload()` frees the
module's ELF segments, for the same reason MMALIB/TIDL's other cleanup
ordering matters — see
[C Static Lib Backend — Module Unload Lifecycle](../firmware/design-deep-dive.md#dynamic-module-loading-dload).

## Known Limitations

- **`argmax`/`argmin` reducing to a single channel**: `axis=1` (channel)
  with `keepdims=True` on an input where that leaves exactly one output
  channel hits a TIDL library limitation (a "zero channels processed per
  call" internal error) for some input configurations. Prefer reducing
  over a spatial axis instead, or treat the case as `xfail` if it's
  intrinsic to the model.
- **Host and hardware are expected to match.** A large gap between
  `c7x_host` and `c7x_dload`, or a subgraph that is wrong on both, has so far
  always been an import or memory bug rather than int8 rounding (missing
  multi-output buffers, rank < 4 tensors laid out differently at the
  subgraph boundary, TVM tensors sharing a bank with TIDL scratch). Check
  `numOutputBuf` in the subgraph's `params_1.bin` against its output count
  and run the subgraph alone before suspecting calibration;
  `tidl-tests/test_tidl_subgraph_io.py` covers the known cases.
- **Element-wise ops require rank exactly 4.** A sub-4D use (e.g. an FC
  bias add with shape `(1, N)`) is rejected by the pattern's constraint
  check rather than being offloaded and crashing at runtime.
- **`topk` always returns both values and indices.** Request
  `ret_type="both"` and extract index `[0]` for values-only usage.
- **The dtype gate is one blanket allowlist, not per-op.** Every pattern's
  constraint check accepts only {float32, int8, int16, uint8} dtypes, with
  no op-specific exceptions. A dtype that some reference TIDL importer
  permits for a specific op (e.g. int32 as `take`'s data input, or
  int32/int64 for an elementwise `mod`) is still declined here, since the
  allowlist doesn't vary per op. An op whose rank/shape cannot be
  statically determined is declined too, rather than optimistically
  accepted — this trades offload coverage on dynamic-shape models for not
  risking a mis-parse.
- **`strided_slice` only supports a single axis with unit stride.**
  Multi-axis `axes`/`begin`/`end`/`strides`, or any stride other than 1,
  is declined rather than silently executed with the wrong bounds.
- **`nn.pad` only supports constant-mode, 4-D, H/W-only padding.** Any
  non-`"constant"` `pad_mode`, a non-4-D input, or non-zero N/C (batch/
  channel) padding is declined.
- **`split` is capped at 16 output tensors.** TIDL's internal slice-points
  buffer is fixed-size; a larger split is declined rather than overflowing
  it.
- **`take` declines when `data` (not just `indices`) is a constant.** The
  common inverse case — a constant embedding table gathered by variable
  token ids — offloads fine; a fully-constant gather does not.

## Testing

```bash
cd tests/ti-dsp-runtime

# Partition + codegen — needs the .so (eligibility), no hardware
pytest tidl-tests/test_tidl_partition.py tidl-tests/test_tidl_codegen.py -v

# Per-layer partition tests — needs the .so, no hardware
pytest tidl-tests/test_tidl_layer_offload.py -k TestLayerPartition -v

# Eligibility rules: decline table, constraint coverage, partition snapshots
pytest tidl-tests/test_tidl_declines.py tidl-tests/test_tidl_constraint_coverage.py \
  tidl-tests/test_tidl_partition_snapshot.py tidl-tests/test_tidl_allownode.py -v

# Numeric check of accepted configs on AM67A (serial; one board)
pytest tidl-tests/test_tidl_declines_hw.py --dsp-mode=c7x_dload --board j722s-evm -v

# Import pipeline tests (needs tidl_model_import_relax.so)
pytest tidl-tests/test_tidl_relax_import.py -v

# Per-layer hardware tests on AM67A (all supported layer types)
TI_CGT_C7000_PATH=<path to TI C7000 CGT> \
  pytest tidl-tests/test_tidl_layer_offload.py -k TestLayerHardware -v

# Full model hardware tests
pytest tidl-tests/test_tidl_resnet_e2e.py -v -s
pytest tidl-tests/test_tidl_mv2_e2e.py -v -s
pytest tidl-tests/test_yolo_dsp.py -v -s
```

Requirements vary by test tier: pure partition/codegen tests need only
TVM; import and hardware tests additionally need
`tidl_model_import_relax.so` (built from a separate TIDL source tree),
`TI_CGT_C7000_PATH`, and, for hardware tests, a connected AM67A/J722S
board. See `tests/ti-dsp-runtime/tidl-tests/README.md` for the full test
list and per-file requirements.

## Related Documentation

- [MMALIB Integration](mmalib-integration.md) — the other C7x MMA offload
  path; firmware `--tidl`/`--mmalib` linkage, board differences
- [C Static Lib Backend](c-static-lib.md) — target configuration, DLOAD
  deployment
- [Firmware Design Deep-Dive](../firmware/design-deep-dive.md) — DLOAD
  module unload ordering, symbol export table

## Firmware-side wrapper

The TIDL wrapper `src/runtime/ti_dsp/tidl/tidl_api.c` (with `tidl_api_mem.c`
and `ti_mem_manager.c`) is compiled into the `c7x_compute` firmware when it is
built `--tidl ON`, and exported through the DLOAD symbol table as
`init_tidl_subgraph`, `process_tidl_subgraph` and `free_tidl_subgraph`. A
TIDL `lib0.out` holds only the generated bridge, the embedded `tidl_net_N` /
`tidl_io_N` blobs and `tidl_bridge_cleanup`, so building it needs neither
`itidl_ti.h` (c7x-mma-tidl) nor `ivision.h` (PSDK).

Consequences:

- TIDL modules need firmware service version 4.2.0 or later. On older
  firmware DLOAD fails to resolve `init_tidl_subgraph`.
- The module-to-firmware contract is the three signatures in `tidl_api.h` plus
  the `tvm_tidl_rt_info` layout.
- Changing `tidl_api.c` (tracing, `flowCtrl`, `TIDL_COPY_NETWORK_BUF`) on
  hardware needs a firmware rebuild, `deploy-c7x.sh` and a reboot, not a model
  recompile. For `c7x_host`, re-stage the
  [TIDL tools directory](#tidl-tools-directory), whose `host/` holds the
  compiled glue.
- The firmware compiles the three files with the old module flags (`--c99`,
  `-O3 --auto_inline=500`) and with `printf` mapped to `shm_printf`, which is
  what DLOAD bound a module's `printf` to. With the firmware's own `-O2` and
  RTS `printf` (which the per-layer cycle table printed after every inference
  goes through), TIDL inference is slower.
- The wrapper's pool state (`init_mem_regions`, scratch pointers) lives for the
  firmware's lifetime, shared by every loaded module, as the physical L1/L2/L3
  regions already were.

## TIDL tools directory

Compiling a TIDL-offloaded model reads prebuilt TIDL files: the import library
that partitions and imports, the tools it runs, and, for `c7x_host`, the TIDL
and MMALIB x86 libraries. They all
live in one directory with a fixed layout:

```
tvm/data/ti_dsp/tidl/
  tidl_model_import_relax.so      partition gate + import (TIDL_relax* FFI)
  tidl_model_custom_import.so     loaded by the above (RUNPATH $ORIGIN)
  tidl_tools/
    PC_dsp_test_dl_algo.out       calibration, run by the import library
    ti_cnnperfsim.out             network compiler, run by the import library
    device_config.cfg             L2/MSMC sizes, read at TIDL_relaxInit
    tidl_graphVisualiser.out      required by the import-time file check
  host/                           c7x_host link
    libtidl_api_host.a            tidl_api.c and helpers, -DHOST_EMULATION
    libtidl_{algo,ref,priv,kernels,avx_kernels,custom}.a
    libmmalib_x86_64.a, libmmalib_cn_x86_64.a, libcommon_x86_64.a
```

`tidl_api.h` in the same directory is a TVM source file, not part of the
staged contents.

**Lookup.** `python/tvm/relax/backend/tidl/tools.py` is the only code that
finds the directory, and every consumer goes through it (`_gate.py` for the
import library and tools, `_build_c7x_host` for `host/`):

1. `config["tidl_tools_dir"]`, if set;
2. otherwise the copy in the package, `tvm/data/ti_dsp/tidl`;
3. otherwise an error that names the directory and the missing files.

A configured directory that is missing or incomplete is an error; it never
falls back to the packaged copy. No environment variable is read: a stale one
would silently mix files from different TIDL builds, and the import library,
tools and host libraries must all come from one build. The import
library can be loaded once per process, so asking for a second, different
directory in the same process is an error too.

**Staging.** Nothing in a c7x-mma-tidl build has this layout (the files come
from five places in it, plus `ivision.h` and MMALIB from the Processor SDK), so
`packaging/ti_dsp/stage_tidl_tools.sh` assembles it:

```bash
packaging/ti_dsp/stage_tidl_tools.sh --c7x-mma-tidl <built tree> \
    --psdk <PSDK RTOS J722S> [--mmalib <MMALIB root>] <dest>
```

It copies the import library and tools, and builds `libtidl_api_host.a` with the dsp-cpp harness's
own `tidl_api_host` target (`-DTIDL_GLUE_ONLY=ON`) against the same tree's
`itidl_ti.h` as the `libtidl_*.a` it copies. A glue library built against a
different `itidl_ti.h` would shift struct layouts without any error.

There are two callers, so a source tree and a wheel get identical files:

- **Source tree:** `src/runtime/ti_dsp/build_runtime.sh tidl-tools` stages into
  `python/tvm/data/ti_dsp/tidl` (git-ignored), reading `C7X_MMA_TIDL_PATH`,
  `PSDK_INSTALL_PATH` and optionally `MMALIB_PATH`. `build_tvm.sh --x86` runs it
  (with `--board`) when TIDL is on (never for beagley-ai), `build_all.sh` runs it
  for `j722s-evm`, and so does the Jenkins `TIDL Tools Directory` stage. These SDK
  variables are read only here, when the directory is built; compiling a
  model never reads them.
- **Wheel:** `build_wheel.sh --tidl ON` packages `python/tvm` as-is, so it
  carries the directory staged in the source tree, and checks that it is
  complete. `--tidl OFF` (BeagleY-AI) removes it from the wheel.

Re-stage after rebuilding c7x-mma-tidl, and after editing `tidl_api.c`,
`tidl_api_mem.c`, `ti_mem_manager.c` or `tidl_host_stubs.c` if you run
`c7x_host`: the harness links `host/libtidl_api_host.a` rather than compiling
them. (On `c7x_dload` the firmware compiles them, see
[Firmware-side wrapper](#firmware-side-wrapper).)

**Testing another TIDL build.** Stage it to a scratch directory and point the
compiler at it, or pass it to the test suite:

```bash
packaging/ti_dsp/stage_tidl_tools.sh --c7x-mma-tidl ~/c7x-mma-tidl-new \
    --psdk $PSDK_INSTALL_PATH /tmp/tidl-new
pytest --rootdir=tests/ti-dsp-runtime tests/ti-dsp-runtime/tidl-tests/ \
    --dsp-mode=c7x_host --tidl-tools-dir=/tmp/tidl-new
```

## Output info from the import library

TVM needs, for each output of an imported subgraph, what TIDL writes: the
element type, channels, padding channels and channel pitch, batches and dims,
buffer size, scale, zero point and output name. It uses them to grow the
output storage (TIDL writes padding channels plus one spare past the logical
tensor; see `PadTIDLOutputStorage`) and to cast outputs whose type differs
from the one TVM declared (`_fix_output_dtype_mismatches`).

After `TIDL_relaxPostProcessNet` for each subgraph, `tidl_import` calls
`TIDL_relaxGetOutputInfo(artifacts_dir, sg_id)` in the import library
(`output_info.query`) and keeps the records in the artifacts under
`"outputs"`. The library reads the `sTIDL_IOBufDesc_t` it wrote to
`subgraph<N>_params_1.bin` with the header it was built against, so TVM never
parses that struct and ships no copy of its layout. `params_1.bin` is still
embedded in the module: the firmware's `tidl_api.c` reads it on the device.

The compile fails, rather than warning, when:

- the library reports an error (a missing or wrong-size descriptor);
- the subgraph was imported without the network compiler (`compiled` is
  false: a missing `ti_cnnperfsim.out`, or a float or 32-bit import), because
  the padding TIDL writes is then unknown;
- the library predates `TIDL_relaxGetOutputInfo`: rebuild c7x-mma-tidl and
  re-stage the TIDL tools directory. There is no fallback to parsing the file
  in Python.

Earlier versions parsed `params_1.bin` in Python from a layout table generated
from `itidl_io.h`, and before that only logged a warning when they could not,
which shipped the model without the output padding.
