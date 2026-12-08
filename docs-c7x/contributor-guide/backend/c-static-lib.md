# C Static Lib Backend

The `c_static_lib` backend is a specialized C code generator for TVM that produces
standalone static binaries for Relax VM execution. It generates portable C/C++
code suitable for embedded deployment, including optimized support for TI C66x
and C7x DSP processors.

## Table of Contents

- [Overview](#overview)
- [Target Configuration](#target-configuration)
- [Quick Start](#quick-start)
- [C66x DSP Quick Start](#c66x-dsp-quick-start)
- [C7x DSP and DLOAD Deployment](#c7x-dsp-and-dload-deployment)
- [C7x DMA Tiling](#c7x-dma-tiling)
- [Pass Ordering (Critical)](#pass-ordering-critical)
- [te.extern → call_extern → CodeGenCStaticLib Chain](#teextern-call_extern-codegencstaticlib-chain)
- [DMA Injection Pipeline](#dma-injection-pipeline)
- [ConstReachability and the Decline-Branch Helper](#constreachability-and-the-decline-branch-helper)
- [Architecture](#architecture)
- [C++ API for VM Operations](#c-api-for-vm-operations)
- [Building and Testing](#building-and-testing)

## Overview

### When to Use c_static_lib

Use the `c_static_lib` backend when you need:

- **Static binary deployment**: Self-contained executables without shared library
  dependencies
- **Embedded systems**: Resource-constrained environments (microcontrollers, DSPs)
- **Cross-compilation**: Portable C code that compiles on any target toolchain
- **DSP deployment**: Optimized code generation for TI C66x/C7x processors

### Key Features

- Complete C code generation for TVM Relax VM
- Automatic wrapper function generation for easy integration
- Parameter serialization in binary or C source formats
- Multi-input/multi-output model support
- TI DSP support with cycle-accurate profiling
- C++ API mode for reduced FFI overhead (~12% faster on DSP)

## Target Configuration

### Basic Usage

```python
import tvm
from tvm import relax

# Basic c_static_lib target
target = tvm.target.Target("c_static_lib")

# Target TI C66x DSP
target = tvm.target.Target("c_static_lib -mcpu=c66x")

# Target TI C7x DSP (AM67A/J722S via DLOAD)
target = tvm.target.Target("c_static_lib -mcpu=c7x")

# Compile model
mod = relax.transform.LegalizeOps()(mod)
ex = relax.build(mod, target=target)
```

### Target Attributes Reference

See [Compiling with `relax.build` — Target Attributes Reference](../../user-guide/compile-relax-build.md#target-attributes-reference)
for the full attribute table (including `tidl-kernels`/`tidl-runtime`,
not reproduced here).

### TI DSP Runtime

When `-mcpu=c66x` or `-mcpu=c7x` is specified, the generated code targets
the TI DSP runtime (`src/runtime/ti_dsp/`) instead of the standard TVM VM
runtime. The code generator handles this switch automatically: it emits
DSP-specific headers, `TVM_DSP_EXPORT` on entry points, TI compiler
pragmas for loop optimization, and calls to `TVMDSPBuiltin*` functions
instead of the standard VM FFI dispatch.

The DSP runtime is a lightweight, self-contained C++14 library (~100 KB)
designed for bare-metal and RTOS environments. Key differences from the
standard TVM runtime:

- **No VM class** — c_static_lib emits direct function calls to builtin
  stubs instead of bytecode interpretation
- **Static memory pools** — pre-allocated L2 SRAM (fast) and L3/DDR
  (main) pools with bump-pointer allocation; no `malloc()` at runtime
- **No exceptions or RTTI** — error handling via `ModelError` enum
  return codes, compatible with TI CGT compiler constraints
- **C struct FFI** — 16-byte `TVMFFIAny` with manual ref counting
  instead of C++ `tvm::ffi::Any` with smart pointers
- **Platform abstraction** — implementations for host emulation (PC),
  C66x (AWRL6844), and C7x (AM67A/J722S)

See [DSP Runtime Internals](../dsp-runtime/internals.md) for build
instructions, memory architecture, and platform configuration. The full
`model.h` C++ API reference is in `src/runtime/ti_dsp/MODEL_API.md` in
the source tree.

## Quick Start

### 1. Compile a Model

```python
import tvm
from tvm import relax
import numpy as np

# Load or create your model
# Example: Simple MLP
from tvm.script import ir as I, relax as R

@I.ir_module
class MLPModule:
    @R.function
    def main(x: R.Tensor((1, 784), "float32")):
        # ... model definition
        pass

# Compile with c_static_lib backend
target = tvm.target.Target("c_static_lib")
mod = relax.transform.LegalizeOps()(MLPModule)
ex = relax.build(mod, target=target)

# Export artifacts
ex.export_library("model_lib.so")
```

### 2. Generated Files

After compilation, you get:
- `lib0.c` - Main computation kernels
- `lib1.c` - Additional kernels (for large models, split for parallel build)
- `lib0.h` - Header with function declarations
- `weights.bin` - Model parameters (if binary mode)

### 3. Integration Example

```c
#include "lib0.h"
#include <tvm/runtime/crt/ndarray.h>

int main() {
    // Allocate input/output tensors
    NDArray input = /* ... */;
    NDArray output = cg_main(input);
    // Process output
    return 0;
}
```

## C66x DSP Quick Start

### Target Configuration for C66x

```python
import tvm

# C66x with default optimizations (recommended)
target = tvm.target.Target("c_static_lib -mcpu=c66x")
# Defaults enabled: -use-cpp-api=1, -skip-runtime-checks=1

# With layer profiling
target = tvm.target.Target("c_static_lib -mcpu=c66x -profile-layers=1")

# Disable optimizations for debugging
target = tvm.target.Target(
    "c_static_lib -mcpu=c66x "
    "-skip-runtime-checks=0 "
    "-use-cpp-api=0"
)
```

### Build Environment Setup

```bash
# Required environment variables
export TI_CGT_C6000_PATH=/path/to/ti-cgt-c6000_8.5.0.LTS
export CCS_ROOT=/path/to/ccs

# Build DSP runtime
cd $TVM_HOME/src/runtime/ti_dsp
mkdir build && cd build
cmake ..
cmake --build .
```

### Run on C66x Hardware

```bash
# Deploy and run
$TVM_HOME/src/runtime/ti_dsp/scripts/run_on_c66x.sh program.out

# With extended timeout (milliseconds)
$TVM_HOME/src/runtime/ti_dsp/scripts/run_on_c66x.sh program.out --timeout 120000
```

### DSP Test Framework

```bash
cd $TVM_HOME
export PYTHONPATH=$TVM_HOME/python:$PYTHONPATH

# Run on C66x host emulation
pytest tests/ti-dsp-runtime/dsp-tests/ -v --dsp-mode=c66x_host

# Run on C66x hardware
pytest tests/ti-dsp-runtime/dsp-tests/ -v --dsp-mode=c66x

# With layer profiling
pytest tests/ti-dsp-runtime/dsp-tests/ -v --dsp-mode=c66x --profile-layers
```

## C7x DSP and DLOAD Deployment

The c_static_lib backend supports deploying TVM-compiled models to the TI C7x
DSP on the AM67A (J722S) SoC via runtime dynamic loading. Instead of
linking the model into the DSP firmware at build time, the generated code is
compiled into a relocatable C7x ELF module that the firmware's DLOAD
dynamic linker loads at runtime over RPMessage IPC from Linux.

### End-to-End Flow

```
  Dev Host                                   AM67A / J722S Board
 ─────────                                  ────────────────────

 ┌────────────────────────┐
 │    TVM Compiler        │
 │    (Python)            │
 │                        │
 │ target = "c_static_lib │
 │           -mcpu=c7x"   │
 └──────────┬─────────────┘
            │
            │  relax.build()
            ▼
 ┌──────────┴─────────────┐
 │                        ├───▶  lib0.c       (computation kernels)
 │   c_static_lib codegen     │
 │                        ├───▶  weights.bin  (model parameters)
 └──────────┬─────────────┘
            │
            │  TI CGT C7000 compiler
            │  + DLOAD linker script
            ▼
 ┌──────────┴─────────────┐     Relocatable C7x ELF:
 │                        │      .text           compiled lib0.c
 │   lib0.out             │      .rodata.weights embedded weights.bin
 │   (DLOAD module)       │      --dynamic=lib   relocatable
 │                        │      --import=        symbols from firmware
 └──────────┬─────────────┘
            │
            │  scp to AM67A
            │
  ══════════════════════════════════════════════════════════════════════════════
            │
            ▼
 ┌──────────┴─────────────┐          ┌────────────────────────────┐
 │                        │  RPMsg   │                            │
 │  c7x_compute CLI       ├─────────▶│  C7x DSP Firmware          │
 │  (ARM Linux)           │  IPC     │  (FreeRTOS)                │
 │                        │          │                            │
 │  1. load lib0.out      ├─────────▶│  DLOAD: parse ELF,         │
 │                        │          │    allocate in DDR heap,   │
 │                        │          │    resolve exported syms,  │
 │                        │          │    apply relocations       │
 │                        │          │                            │
 │  2. infer              ├─────────▶│  Call cg_main_dsp():       │
 │     --input X.bin      │          │    build DLTensors from    │
 │                        │◀─────────┤    shared DDR, run model,  │
 │                        │          │    write output to DDR     │
 │                        │          │                            │
 │  3. unload             ├─────────▶│  Free module segments      │
 │                        │          │                            │
 └────────────────────────┘          └────────────────────────────┘
```

### Target Configuration for C7x

```python
import tvm

# C7x with default optimizations (recommended)
target = tvm.target.Target("c_static_lib -mcpu=c7x")

# With layer profiling
target = tvm.target.Target("c_static_lib -mcpu=c7x -profile-layers=1")
```

When `mcpu=c7x` is set, the following defaults apply:

| Attribute | Default | Effect |
|-----------|---------|--------|
| `use-cpp-api` | `true` | Direct C++ calls instead of FFI dispatch (~12% faster) |
| `skip-runtime-checks` | `true` | Skip tensor shape/type validation (~5% faster) |
| `constants-byte-alignment` | `64` | 64-byte alignment for cache-line efficiency |

The code generator emits `#include <c7x.h>` (vs `<c6x.h>` for C66x),
`TVM_DSP_EXPORT __declspec(dllexport)` on wrapper functions for DLOAD
symbol visibility, TI `#pragma MUST_ITERATE` / `#pragma UNROLL` for loop
optimization, and a `cg_main_dsp` entry point that the firmware resolves
by name at load time.

### Weight Handling

TVM serializes model parameters (convolution filters, biases, batch norm
statistics, etc.) into `weights.bin` using its binary parameter format.
For C7x DLOAD deployment, these weights are embedded directly into the
ELF module:

```
 weights.bin                         lib0.out (ELF)
 ┌───────────┐                       ┌────────────────────────┐
 │ TVM param │    bin_to_asm.py      │ .text                  │
 │ format    ├──────────────────────▶│ .rodata.weights:       │
 │ (binary)  │    converts to TI     │   _binary_weights_..   │
 └───────────┘    assembly with      │   _binary_weights_..   │
                  .sect directive    │   _binary_weights_..   │
                                     └────────────────────────┘
```

The `bin_to_asm.py` script converts `weights.bin` to a TI assembly file
with a `.rodata.weights` section directive, exposing three symbols:
- `_binary_weights_bin_start` -- pointer to weights data
- `_binary_weights_bin_end` -- end marker
- `_binary_weights_bin_size` -- total size in bytes

The linker script places `.rodata.weights` alongside other read-only data.
At load time, DLOAD allocates space for the entire ELF in the TVM DDR
heap (352 MiB), and the firmware's TVM model manager locates the weights
via the exported symbols and constructs DLTensor descriptors from the TVM
binary parameter format.

Embedding weights avoids a separate `model-load` IPC step and keeps the
deployment as a single file (`lib0.out`). For ResNet-18, this produces a
~47 MB ELF containing ~1 MB of code and ~46 MB of weights.

### Building a DLOAD Module

The build process uses a two-stage link with TI CGT C7000:

**Stage 1** -- Build a pseudo-firmware (`dsp_syms.out`) containing stub
`__declspec(dllexport)` declarations of the symbols the firmware exports
(spanning the C library, TVM runtime, VM builtins, math, and MMALIB
wrappers -- see [Firmware Architecture -- Dynamic Module Loading
(DLOAD)](../firmware/architecture.md#dynamic-module-loading-dload) for the
current count). This provides link-time symbol definitions so the TI
linker can resolve references in `lib0.c` without the actual firmware
binary.

**Stage 2** -- Compile `lib0.c` with the TI C++ compiler and link it
against `dsp_syms.out` using the DLOAD linker script (`c7x_dynmod.cmd`):
- `--dynamic=lib` -- produce a relocatable shared library ELF
- `--relocatable` -- emit C7x dynamic relocation entries
- `--import=<symbol>` -- declare symbols resolved by DLOAD at runtime
- `.rodata.weights` section with embedded `weights.bin`

The output `lib0.out` is a standard C7x ELF that DLOAD can parse and
relocate into DSP memory at runtime.

The dynmod build infrastructure lives in the `tvm` repo, under
`src/runtime/ti_dsp/dynmod/`:
- `dynmod/c7x_dynmod/c7x_dynmod.cmd` -- DLOAD linker script
- `dynmod/c7x_dynmod/dsp_syms.c` -- pseudo-firmware symbol stubs
- `dynmod/CMakeLists.txt` -- standalone cmake project, target `c7x_dynmod`
- `src/runtime/ti_dsp/scripts/bin_to_asm.py` -- weights embedder

The `tests/ti-dsp-runtime` repository's `dsp-cpp/CMakeLists.txt` can also
drive this build (via `-DC7X_DYNMOD=ON`), referencing the same files in
the `tvm` repo rather than a local copy.

### Running on AM67A Hardware

The C7x firmware and host CLI are in `src/runtime/ti_dsp/firmware/c7x/`.
See [Deploying and Checking the Firmware](../../user-guide/deploying-firmware.md)
for deploying and checking it, [Firmware Architecture](../firmware/architecture.md)
for the CLI, and
[Firmware Design Deep-Dive](../firmware/design-deep-dive.md) for
architecture and DLOAD internals.

```bash
# On dev host: compile model and build DLOAD module
target = tvm.target.Target("c_static_lib -mcpu=c7x")
# ... (produces lib0.c + weights.bin)
# ... (TI CGT C7000 build produces lib0.out)

# On dev host: copy to board
scp lib0.out root@am67a:/tmp/

# On AM67A: load, infer, unload
c7x_compute load /tmp/lib0.out
c7x_compute infer <handle> 0 --input in.bin --output out.bin --dtype float32
c7x_compute unload <handle>
```

### Automated Testing (pytest)

The `tests/ti-dsp-runtime` repository provides end-to-end pytest tests that
automate the full pipeline: TVM compilation, C7x ELF build, SCP to board,
and inference verification.

```bash
cd $TVM_HOME
export PYTHONPATH=$TVM_HOME/python:$PYTHONPATH

# Conv2D on C7x via DLOAD
pytest tests/ti-dsp-runtime/dsp-tests/test_conv2d_dsp.py -v --dsp-mode=c7x_dload

# ResNet-18 on C7x via DLOAD
pytest tests/ti-dsp-runtime/dsp-tests/test_resnet_dsp.py -v --dsp-mode=c7x_dload --use-cpp-api
```

### Components

The C7x flow consists of the following components:

| Component | Path |
|-----------|------|
| c_static_lib code generator | `src/target/c_static_lib/` |
| TI DSP runtime | `src/runtime/ti_dsp/` |
| `bin_to_asm.py` (weights embedder) | `src/runtime/ti_dsp/scripts/` |
| DLOAD linker script + stubs | `src/runtime/ti_dsp/dynmod/c7x_dynmod/` |
| C7x DLOAD build scripts (test harness) | `dsp-cpp/` |
| DSP firmware + host CLI | `src/runtime/ti_dsp/firmware/c7x/` |
| pytest integration tests | `dsp-tests/` |

## C7x DMA Tiling

When targeting `c_static_lib -mcpu=c7x`, the compiler automatically applies
DMA-based double-buffered tiling to conv2d layers whose working set
exceeds the L2 SRAM budget.  This overlaps data movement (DDR to L2)
with computation using the C7x DMA engine.

### How It Works

The DMA tiling pipeline has three stages:

**Stage 1 -- Scheduling (Relax pipeline)**

`ScheduleC7xDMATiling` runs after `FuseTIR`.  For each PrimFunc it
tries three strategies in order, applying the first one that matches:

1. **NHWC H-tiling** (preferred, `conv2d_nhwc` blocks) -- splits the
   output height (H) loop so each tile's input activation strip
   (double-buffered) fits in the L2 SRAM budget (default 384 KB). Works
   with fused quantized kernels because per-channel post-conv ops
   (requantize, bias, relu, clip, cast) are independent of H. Also
   caches weights into L2 (invariant across H-tiles) when they fit
   alongside the double-buffered input strip.
2. **NCHW OC-tiling** (legacy, `conv2d_nchw` blocks) -- splits the
   output-channel loop into `oc_outer` / `oc_inner` so input + weight
   tiles fit double-buffered in the L2 budget. Only applied to
   standalone conv2d (skipped if the PrimFunc has fused post-conv
   blocks, since OC-tiling breaks per-output-channel fused ops).
3. **N-tiling** (`dequantize_matmul_acc` blocks) -- caches the weight
   matrix into L2 if it fits; SW-pipelined N-tiling for weights that
   don't fit is not yet implemented.

Whichever strategy applies, matching `cache_read`s are inserted into
`global.l2sram` scope, copy loops are fused into a single flat loop per
cache block, and the outer loop is annotated with software pipeline
metadata (e.g. for OC-tiling: `software_pipeline_stage = [0, 0, 1]`
(DMA, DMA, compute), `software_pipeline_order = [0, 1, 2]`,
`software_pipeline_async_stages = [0]`).

**Stage 2 -- TIR lowering (custom C7x TIR pipeline)**

`_c7x_dma_tir_pipeline()` is a stripped-down fork of the default TIR
pipeline tailored for a single-core CPU DSP (no GPU, no threads, no
shared memory).  The key difference: `LowerAsyncDMA` and
`LowerDMAToExtern` run immediately after `FlattenBuffer`, before
`NarrowDataType(32)`.

`NarrowDataType(32)` converts int64 loop indices to int32, which
changes the index arithmetic enough that `IdentifyMemCpy` (used by
`LowerAsyncDMA`) can no longer prove contiguity of the copy regions.
Running DMA lowering while indices are still int64 avoids this.

The pass ordering:

```
InjectSoftwarePipeline   -- expand annotations into async prologue/body/epilogue
LowerOpaqueBlock
FlattenBuffer            -- flatten multi-dim buffers to 1D
LowerAsyncDMA            -- convert copy loops to dma_copy/dma_wait intrinsics
LowerDMAToExtern         -- convert intrinsics to call_extern("tvm_dsp_dma_copy", ...)
NarrowDataType(32)       -- safe now, DMA calls are opaque externs
StorageRewrite
MakePackedAPI
```

**Stage 3 -- C codegen and linking**

The c_static_lib codegen emits `tvm_dsp_dma_copy()` and
`tvm_dsp_dma_wait()` as regular C function calls.  The DSP runtime
header (`dma/tvm_dsp_dma.h`) is included via `kDSPHeaders` in the code
template.  At link time, the calls resolve to:

- **Host emulation** (`tvm_dsp_dma_host.c`): synchronous `memcpy`
- **C7x hardware** (`tvm_dsp_dma.c`): synchronous `memcpy` (Phase 1);
  TI DmaUtilsAutoInc3d async DMA planned for Phase 3

### Generated Code Structure

For a conv2d with OC=128 tiled at oc_tile=64 (2 tiles):

```c
// Prologue: DMA tile 0 (input + weight) as a group
tvm_dsp_dma_copy(0, &l2_buf[0],      &ddr_input[0],  460800, 0);
tvm_dsp_dma_copy(0, &l2_buf[921600], &ddr_weight[0],  73728, 0);

// Body: DMA tile 1, overlapped with compute on tile 0
tvm_dsp_dma_copy(0, &l2_buf[115200],  &ddr_input[0],  460800, 0);
tvm_dsp_dma_copy(0, &l2_buf[995328],  &ddr_weight[73728], 73728, 0);
tvm_dsp_dma_wait(0, 1);   // wait for tile 0 DMA (allow 1 group in flight)
// ... compute on tile 0 using l2_buf[0..] ...

// Epilogue: compute on tile 1
tvm_dsp_dma_wait(0, 0);   // wait for tile 1 DMA (all complete)
// ... compute on tile 1 using l2_buf[115200..] ...
```

The `dma_wait(queue, max_inflight)` calls synchronize at the group
level.  Each async commit group contains 2 copies (input + weight).
`max_inflight=1` means "at most 1 group still in flight", so the
prologue group must be done before compute starts, while the body
group can overlap with tile 0 computation.

### Tiling Decisions

The pass skips tiling when the full working set fits in L2.  For a
standalone (non-fused) 4-layer conv2d stack -- the scenario the legacy
NCHW OC-tiling strategy targets:

| Layer | IC  | OC  | KH | Working set | Tiled? |
|-------|-----|-----|----|-------------|--------|
| conv0 | 3   | 64  | 3  | 12 KB       | no     |
| conv1 | 64  | 64  | 3  | 246 KB      | no     |
| conv2 | 64  | 128 | 3  | 282 KB      | no     |
| conv3 | 128 | 128 | 3  | 256 KB      | yes (oc_tile=64) |

Only conv3 exceeds the 192 KB half-budget (384 KB / 2 for
double-buffering) and gets tiled.

Note: fused quantized conv2d stacks (requantize/bias/relu/clip/cast
fused into the same PrimFunc) are skipped by NCHW OC-tiling and instead
go through NHWC H-tiling (see "How It Works" above), which tiles on
output height rather than output channel.

### DMA Runtime API

```c
// Initiate async 1D DMA transfer (DDR <-> L2 SRAM)
int tvm_dsp_dma_copy(int queue_id, void* dst, const void* src,
                     int size, int bypass_cache);

// Wait until in-flight transfers on queue <= max_inflight
int tvm_dsp_dma_wait(int queue_id, int max_inflight);
```

The API is defined in `src/runtime/ti_dsp/dma/tvm_dsp_dma.h`.
Phase 1 provides synchronous (memcpy) implementations for both host
emulation and C7x hardware.

### File Inventory

| File | Role |
|------|------|
| `python/tvm/relax/transform/schedule_c7x_dma.py` | ScheduleC7xDMATiling pass |
| `python/tvm/tirx/compilation_pipeline.py` | `_c7x_dma_tir_pipeline` with reordered DMA lowering |
| `python/tvm/tirx/transform/lower_dma_to_extern.py` | `LowerDMAToExtern` pass (TIR intrinsics to call_extern) |
| `src/target/c_static_lib/codegen_c_static_lib_templates.h` | `kDSPHeaders` includes `dma/tvm_dsp_dma.h` |
| `src/runtime/ti_dsp/dma/tvm_dsp_dma.h` | DMA API header |
| `src/runtime/ti_dsp/dma/tvm_dsp_dma.c` | C7x hardware stub (memcpy, Phase 1) |
| `src/runtime/ti_dsp/dma/tvm_dsp_dma_host.c` | Host emulation stub (memcpy) |
| `src/tir/transforms/lower_async_dma.cc` | `LowerAsyncDMA` (upstream TVM, uses IdentifyMemCpy) |
| `src/tir/analysis/identify_memcpy.cc` | `IdentifyMemCpy` (upstream TVM, contiguity proof) |

## Pass Ordering (Critical)

The pass ordering in `python/tvm/relax/backend/cpu_generic/pipeline.py`
determines whether MMALIB offload works. **MMALIB QDQ fusion passes MUST
run before the generic QDQ elimination passes** — otherwise the
`quantize → dequantize` pairs between consecutive quantized layers are
removed, destroying the pattern the MMALIB passes need to match.

### Relax Legalization Pipeline (with `-mmalib=1`)

```
1.  [MMALIB] get_mmalib_qdq_passes()      ← MUST RUN FIRST; sees intact QDQ
1a. DropSafeSoftmaxGuard                  ← drop torch SDPA's where(all(s == -inf), 0,
                                             softmax(s)) guard when s is an unmasked
                                             Q K^T matmul (it can't fire there)
2.  CanonicalizeBindings + DCE            ← collapse PT2E tuple artifacts
3.  EliminateQDQTransparent               ← remove dequant/quant around no-op ops
                                             (max_pool2d, reshape, permute, flatten, cat)
3a. FuseQDQToC7xActivation               ← gelu, silu, hardsigmoid, hardswish → c7x_int8_*
                                             (and silu/hardswish × SE gate → *_gate_multiply)
3b. FuseQDQToC7xAvgPool                   ← global/spatial avg_pool2d → c7x_int8_*_avg_pool
3c. FuseQDQToC7xLayerNorm                ← layer_norm → c7x_int8_layer_norm
4.  FuseQDQToInt8Conv2D                   ← generic int8 conv for non-MMALIB ops
4a. FuseQDQToC7xDwConv1d                  ← its int8 1xK depthwise convs on [1, C, 1, T]
                                             (stride 1-2) → c7x_int8_dwconv1d, or
                                             c7x_int8_dwconv1d_relu when the input is a
                                             zero-point-0 c7x_int8_relu with no other reader
5.  EliminateQDQRoundTrip                 ← remove float round-trip between layers
6.  RewriteDequantize                     ← normalize weight-only quant pattern
7.  DCE
8.  [MMALIB] LegalizeMLPToMMALIBInt16     ← int16 MLP offload; before step 9
9.  FuseDequantizeMatmul                  ← weight-only attention matmul
10. [MMALIB] LegalizeOps(custom map)  |
      [non-MMALIB] ConvertLayoutNHWC +   |  ← mutually exclusive branches
                 LegalizeOps()         |
11. AnnotateTIROpPattern + FoldConstant + FuseOps + FuseTIR   ← Relax → TIR
12. ScheduleC7xDMATiling               ← non-MMALIB conv L2 tiling (TIR)
```

### TIR Pipeline (post-FuseTIR)

```
InjectMMALIBDMA         ← wraps MMALIB call_extern with L2 DMA
ScheduleC7xDMATiling    ← DMA tiling for remaining non-MMALIB conv2d
InjectSoftwarePipeline
LowerOpaqueBlock
FlattenBuffer
LowerAsyncDMA
LowerDMAToExtern        ← tirx.dma_copy/wait → call_extern
NarrowDataType(32)
StorageRewrite
LowerL2SramAlloc        ← Allocate(l2sram) → tvm_l2_alloc
MakePackedAPI
CodeGenCStaticLib
```

### Why MMALIB Passes Run First

Between two consecutive quantized layers, the generic passes
`FuseQDQToInt8Conv2D` and `EliminateQDQRoundTrip` remove the intermediate
`quantize → dequantize` pair. This destroys the very pattern the MMALIB
passes need to match (`dequantize → op → quantize`). Running MMALIB
passes first means they see the intact graph PT2E produced, where every
layer boundary still has explicit quantize/dequantize nodes.

### Centralized Pass Registry

All MMALIB pass construction lives in `ti_mmalib_passes.py` via three
factory functions:

- `get_mmalib_qdq_passes()` — the 8 int8 + int16 QDQ fusion passes, in
  dependency order.
- `get_mmalib_i16_fc_pass()` — `LegalizeMLPToMMALIBInt16` (the LLM path);
  must run after `RewriteDequantize` and before `FuseDequantizeMatmul`.
- `get_mmalib_legalize_map()` — the `{op: legalize_fn}` map handed to
  `LegalizeOps` for the no-quantization int16 legalize path.

`pipeline.py` calls these functions and is never edited directly when a new
MMALIB pass is added — this avoids scattering `if
target.attrs.get("mmalib")` checks throughout the general pipeline code.

## te.extern → call_extern → CodeGenCStaticLib Chain

Every C7x kernel dispatch follows the same four-step chain:

```
Relax op(s)
  → FuseOpsByPattern (composite)
  → PyExprMutator → builder_.call_te(te_fn, ...)
  → te.extern → tirx.call_extern
  → CodeGenCStaticLib → C function call
```

### The Chain in Detail

1. **Relax Pattern Match** — `FuseOpsByPattern` matches a QDQ pattern
   (e.g., `dequantize → conv2d → quantize`) and creates a `Composite`
   function.

2. **Lowering via PyExprMutator** — A custom `PyExprMutator` subclass
   extracts constants, folds quantization math at compile time, and calls
   `builder_.call_te(te_kernel_fn, ...)`.

3. **te.extern Emission** — `te.extern` creates an `ExternOp` that
   lowers to a TIR `PrimFunc` containing a single
   `tirx.call_extern("int32", "kernel_name", ...)`.

4. **CodeGenCStaticLib** — The base `CodeGenC::PrintCallExtern` prints
   `call_extern` as a literal C function call:
   `kernel_name(arg0, arg1, ...)`.

### All te.extern Dispatch Sites

| File | Extern name | Inputs | Output dtype |
|------|-------------|--------|-------------|
| `ti_mmalib_legalize.py` | `mmalib_matmul_i16` | `[a, b]` | int16 |
| `ti_mmalib_legalize.py` | `mmalib_conv2d_i16` | `[data, weight]` | int16 |
| `ti_mmalib_qdq_fusion.py` | `mmalib_conv2d_i8` | `[data, weight, bias, scale, shift]` | int8 |
| `ti_mmalib_qdq_dwconv.py` | `mmalib_depthwise_conv2d_i8` | `[data, weight, bias, scale, shift]` | int8 |
| `ti_mmalib_qdq_fc.py` | `mmalib_matmul_bias_i8` | `[data, weight, bias, scale, shift]` | int8 |
| `ti_mmalib_i16_fc.py` | `mmalib_matmul_bias_i16` | `[data, weight, bias, scale, shift]` | int16 |
| `ti_residual_add.py` | `c7x_int8_residual_add_relu` | `[x, skip, params]` | int8 |
| `fuse_dequantize_matmul.py` | `c7x_dequantize_vecmatmul` | `[act, w, scale]` | float32 |
| `ti_fuse_sdpa_decode.py` | `c7x_sdpa_decode` | `[q, k, v, mask]` | float32 |

See [te-extern-lowering.md](te-extern-lowering.md) for the full compilation
chain, parameter folding, and DMA injection details.

### Two-Names Convention

Every lowering pass uses two distinct names:
- `extern_name`: The literal C symbol (e.g., `"mmalib_conv2d_i8"`) — must match
  firmware DLOAD export table exactly.
- `name_hint`: The `te.extern` `name=` (e.g., `"mmalib_conv2d"`) — only names
  the generated TIR PrimFunc and loop variable.

**Never reuse `extern_name` for `name_hint`** — it creates a local variable
that shadows the function declaration and breaks the build.

## DMA Injection Pipeline

`InjectMMALIBDMA` (TIR pass, `ti_mmalib_inject_dma.py`) wraps each
supported MMALIB `call_extern` with L2 SRAM staging. It runs after
`FuseTIR` and before `ScheduleC7xDMATiling`.

### Supported Kernels (7)

- `mmalib_conv2d_i8`
- `mmalib_conv2d_i8_grouped_loop`
- `mmalib_conv2d_i16`
- `mmalib_depthwise_conv2d_i8`
- `mmalib_depthwise_conv2d_i16`
- `mmalib_matmul_bias_i8`
- `mmalib_matmul_bias_i16`

**Not covered** (always read from DDR directly):
- `mmalib_matmul_i8` / `mmalib_matmul_i16` (bias-less variants)
- `c7x_int8_residual_add_relu` / `c7x_int16_residual_add_relu` (native C7x kernels)

### Injected Structure

```
Allocate l2_guard[guard_bytes]              # prevents SE prefetch underflow
  Allocate l2_input[input_bytes]
    Allocate l2_weight[weight_bytes]        # omitted if weights don't fit L2
      tvm_dsp_dma_copy(l2_input,  ddr_input,  input_bytes)
      tvm_dsp_dma_copy(l2_weight, ddr_weight, weight_bytes)
      tvm_dsp_dma_wait(...)
      mmalib_*(l2_input, l2_weight, ...)
```

The guard allocation (`pad_top × W_in × elem_bytes`, min 128 bytes) bumps
the L2 bump-pointer so the input buffer doesn't start at address 0 —
otherwise the C7x streaming engine's backward-prefetch can underflow.

### Output-Channel Tiling for Oversized Weights

When a plain, ungrouped int8 conv2d's weight tensor doesn't fit the L2
budget but its input does, `InjectMMALIBDMA` tiles the weight by output
channel: emits a loop that DMAs one output-channel chunk at a time and
calls `mmalib_conv2d_i8_sliced` once per chunk. Currently int8-only and
only for ungrouped conv2d.

### L2 SRAM Budget

`ScheduleC7xDMATiling` takes the target's `l2-sram-size`. The C7x TIR
pipeline (`_c7x_dma_tir_pipeline` in `python/tvm/tirx/compilation_pipeline.py`)
derives the other two budgets from the same attribute:

- `InjectMMALIBDMA`: `min(384 KB, l2-sram-size - 4 KB)`. That is 384 KB on
  both J722S (1.25 MB L2 MAIN) and AM62D (1 MB L2 MAIN). The 4 KB covers the
  SE guard buffer and the bump allocator's 128-byte rounding, which the pass
  does not count.
- `LowerL2SramAlloc`: the full `l2-sram-size`, for splitting allocations
  into sequential groups.

The scratch is the L2 MAIN bank on both SoCs, which the firmware hands to
generated code through `tvm_dsp_get_l2_base()`/`tvm_dsp_get_l2_size()`. On
AM62D it is the linker section `.bss:tvm_l2_scratch`, separate from the
runtime's fast pool in the 240 KB L2 AUX bank; the two banks are not
contiguous (`0x7E000000` and `0x7F000000`).

A plan larger than the device's L2 doesn't fail to compile. `tvm_l2_alloc`
falls back to a DDR workspace allocation, which loses the L2 speedup, and
the generated code never frees that allocation.

### File Inventory

| File | Role |
|------|------|
| `python/tvm/relax/transform/ti_mmalib_inject_dma.py` | `InjectMMALIBDMA` TIR pass |
| `python/tvm/tirx/compilation_pipeline.py` | TIR pipeline wiring |
| `python/tvm/tirx/transform/lower_l2sram_alloc.py` | `LowerL2SramAlloc` pass |
| `src/runtime/ti_dsp/dma/tvm_dsp_dma.h` | DMA API header |

## ConstReachability and the Decline-Branch Helper

Two related-but-distinct mechanisms, both driven by `bind_constants=False`
(see [Authoring Passes](authoring-passes.md#the-bind_constants-parameter) for what that flag
actually does):

### ConstReachability: the real, demonstrated hazard

`ConstReachability` (`ti_c7x_const_reachability.py`) answers "is this
operand's value fully determined at compile time, with no runtime input?"
The C7x QDQ-fusion passes run *before* `FoldConstant` on purpose — folding a
weight's `dequantize(int8_const, scale_const)` too early would expand int8
weights back to float32 in `weights.bin`. Running first means these passes
still see plain `Var`s, not yet the `tvm.ir.GenericConst` nodes `FoldConstant`
would otherwise have produced.

That ordering has one demonstrated failure mode: if an *entire* matched
subgraph happens to depend only on constants (e.g. a fixed
continuous-position-bias table applied to a constant coordinate buffer, not
the image), a pass can still wrap it in a `call_extern` to a C7x-only DSP
kernel. `FoldConstant`, running later, tries to evaluate that call eagerly
via a host LLVM JIT to fold it, can't resolve the DSP-only symbol, and
segfaults instead of raising cleanly. `ConstReachability` lets a pass check
reachability *before* choosing the extern path, so an all-constant match
falls through to the portable/generic lowering instead.

**Status: fixed and currently active**, not just a historical note — the
guard (`self._const_reach.is_const(...)`) is live today in all three passes
this shipped in (`be39717c39`, joining a pre-existing guard in
`fuse_dequantize_matmul.py`): `ti_fuse_qdq_c7x_movement.py`,
`ti_fuse_qdq_c7x_relu.py`, and `fuse_dequantize_matmul.py`. Regression
coverage is two-layered: unit tests
(`test_movement_pass.py::test_constant_tensor_input_declines_and_still_compiles`
and the equivalents in `test_relu_pass.py`) assert the match declines *and*
that the module still compiles cleanly through
`LegalizeOps → FoldConstant → FuseOps → FuseTIR`; and the original
real-world trigger — Swin's relative-position-bias table — is exercised
end-to-end via `swin_b`/`swin_v2_{b,s,t}` in
`quantized/test_quantized_torchvision.py`.

### inline_declined_composite: defense-in-depth, not a fix for a reproduced crash

When a lowerer declines a match (its check function returns `False`), the
matched call is not automatically consumed — it remains as a `Call` to the
composite `GlobalVar`. `FuseTIR`'s `TIRFuseMutator` fuses *every*
`Primitive`-tagged `GlobalVar` still in the module regardless of whether
anything still calls it, so a composite left un-consumed depends on legalizing
and fusing cleanly entirely on its own.

`inline_declined_composite` (`ti_c7x_composite_inline.py`) guards against
that: it re-emits the composite's own body back into the caller, restoring
the ungrouped ops `FuseOpsByPattern` started from, and the caller is expected
to run `relax.transform.DeadCodeElimination()(mod)` afterward so the
now-orphaned composite function is actually deleted (inlining only rewrites
the call site). It's called from inside a lowerer's decline branch — it is a
plain helper function, not a standalone pass:

```python
# Inside a PyExprMutator's decline branch (e.g. FuseQDQToC7xMovement)
from tvm.relax.transform.ti_c7x_composite_inline import inline_declined_composite

if not self._eligible(matched):
    return inline_declined_composite(self.builder_, call, func)
```

This landed in `ti_fuse_qdq_c7x_movement.py` and `ti_fuse_qdq_c7x_relu.py`
(commit `b64d0fa3bf`). **Important scope caveat**, added in a follow-up
correction (`d1c0f41f27`): no model on this tree has been shown to *require*
it. `bind_constants=False` maps to `lift_constant_=true` in `fuse_ops.cc`, so
matched constant leaves are lifted to composite *parameters*, not
embedded in the body — a declined composite left in place was measured to
compile cleanly through `LegalizeOps`/`FoldConstant`/`FuseOps`/`FuseTIR`. This
helper is defense-in-depth for the `TIRFuseMutator` invariant above, not a fix
for a crash anyone reproduced on this path.

The intermittent `"Relax.Constant is not supported in primitive functions"`
crash these passes were *once* suspected of causing came from somewhere else
entirely: a stale parameter index in `FunctionCreator::CreateFunction`
(`src/relax/transform/fuse_ops.cc`) when splicing several partially-used
tuple parameters, fixed in `6fe9a33f09`. **If that error reappears, capture
the stack trace and rule this out before reaching for a decline-path
change.**

## Architecture

### Directory Structure

```
src/target/c_static_lib/
|-- codegen_c_static_lib.h           # Core code generator class
|-- codegen_c_static_lib.cc          # Main implementation (~1800 lines)
|-- codegen_c_static_lib_dsp.h       # DSP extension class
|-- codegen_c_static_lib_dsp.cc      # TI DSP pragmas, profiling
|-- codegen_c_static_lib_wrapper.h   # Wrapper generator class
|-- codegen_c_static_lib_wrapper.cc  # C++ wrapper generation
|-- codegen_c_static_lib_templates.h # Code templates (headers, helpers)
|-- weight_packer.cc                 # Weight/constant serialization to weights.bin
```

### Modular Components

| Class | Responsibility |
|-------|----------------|
| `CodeGenCStaticLib` | Core TIR-to-C code generation, inherits from CodeGenC |
| `DSPCodeGenExtension` | Emit TI DSP pragmas, headers, profiling infrastructure |
| `WrapperGenerator` | Generate C++ wrapper functions for exported functions |

### Key Data Structures

```cpp
// Function metadata
struct CGFunctionInfo {
    int64_t max_register_index = -1;  // Maximum register usage
    int64_t num_args = 0;             // Number of input arguments
    bool returns_tuple = false;       // Multi-output detection
    int64_t num_outputs = 1;          // Number of outputs (N for tuple)
    uint64_t total_params = 0;        // Parameter count
    bool was_private = false;         // Visibility control
};

// DSP configuration
struct DSPConfig {
    bool enabled = false;             // Targeting TI DSP
    std::string mcpu;                 // Target CPU (c66x, c7x)
    bool profile_layers = false;      // Per-layer profiling
    bool tidl_runtime = false;        // Emit tidl_bridge_init_all() in cg_main_dsp
    std::vector<std::string> profiled_layer_names;
};
```

## C++ API for VM Operations

The c_static_lib backend includes an optimized C++ API mode (`-use-cpp-api=1`) that
bypasses the FFI layer for VM operations, providing significant performance gains
on embedded targets.

### How It Works

The C++ API replaces verbose FFI dispatch sequences with direct function calls:

**Before (FFI mode)**:
```c
TVMBackendAnyListSetPackedArg(r, 2, stack_ffi_any, 0);
SetFFIAnyInt(&((stack_ffi_any)[1]), (long)0);
TVMBackendAnyListSetPackedArg(c, 5, stack_ffi_any, 2);
// ... 4 more lines
TVMBackendAnyListMoveFromPackedReturn(r, 3, stack_ffi_any, 4);
```

**After (C++ API mode)**:
```c
_r.SetNDArray(3, vm::AllocTensor(_r.GetStorage(2), 0, _c.GetShape(5), _c.GetDType(6)));
```

### Optimization Attributes

| Attribute | Default | Effect |
|-----------|---------|--------|
| `use-cpp-api` | `true` | Direct C++ calls (~12% faster) |
| `skip-runtime-checks` | `true` | Skip tensor validation (~5% faster) |

Both optimizations are **enabled by default** for all c_static_lib targets.

## Building and Testing

Building TVM itself and the DSP runtime (host emulation, C66x, and C7x
variants) is covered by AGENTS.md's Build section at the repository root
(canonical Docker build) and by [DSP Runtime
Internals](../dsp-runtime/internals.md) (native cmake build, per
platform) -- not repeated here.

For running this backend's test suites -- prerequisites, the unit test
table, and the pytest command reference for both `tests/cstatic/` and
the MMALIB-specific suites -- see [DSP Suite](../testing/dsp-suite.md).

## Related Documentation

- [MMALIB Integration](mmalib-integration.md) — QDQ offload pipeline, supported ops, testing
- [te.extern Lowering](te-extern-lowering.md) — Full compilation chain, dispatch sites
- [CodeGenCStaticLib Internals](codegen-cstatic.md) — Code generator architecture, DLOAD symbol resolution
- [Authoring Passes](authoring-passes.md) — Writing new Relax/TIR passes for C7x
- [Extending Quantizer](extending-quantizer.md) — Adding ops to C7xMMAQuantizer
- [Debugging Passes](debugging-passes.md) — pass instruments, Python logging, composite inspection
