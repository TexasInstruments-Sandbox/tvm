# Firmware Architecture

Host-DSP compute service for TI J722S/AM67A that enables Linux applications
to offload data processing and ML inference to the C7x DSP via RPMessage IPC
and shared DDR memory. Includes a dynamic module loader (DLOAD) for loading
and executing TVM-compiled C7x ELF modules at runtime without reflashing
firmware. Part of the TVM DSP runtime (`src/runtime/ti_dsp/`).

The host communicates with the DSP over a binary message protocol defined
in `common/c7x_compute_protocol.h`. Data is transferred through a 512 MB
shared DDR buffer allocated from a DMA heap carveout. See
[Firmware Design Deep-Dive](design-deep-dive.md) for the system
architecture, protocol specification, memory layout, and DLOAD internals.
For deploying and checking the firmware, see
[Deploying and Checking the Firmware](../../user-guide/deploying-firmware.md).
The `c7x_compute` CLI is described [below](#the-c7x_compute-cli).

## Architecture Notes

### Memory Layout

- 512 MB shared DDR from DMA heap carveout (`vision_apps_shared-memories`)
  - 468 MB staging buffer (model ELF + weights, up to ~47 MB for ResNet-18)
  - 12 MB KV cache region (persistent across inferences, used when
    `C7X_INFER_FLAG_KV_RESIDENT` is set)
  - 32 MB result buffer (inference results + 64 KB printf buffer at end)
- 352 MiB cacheable DDR pool at 0x102000000 for TVM inference workspace
  and DLOAD segment allocation (unified from formerly separate heap/scratch)
- L2 SRAM: 1.25 MB (L2RAM_C7x_1_MAIN per TRM) for scratch/fast buffers

### Per-Buffer dmabufs

The 512 MB shared DDR carveout was originally one dmabuf, synced whole on
every inference regardless of how much data actually moved (`struct
dma_buf_sync` has no offset/length, so sync granularity is allocation
granularity). It's now split into independently-allocated, independently-synced
dmabufs: `client->staging` (ELF + weights only, still fixed at
`C7X_STAGING_ADDR`/468 MB since `gen_pool_first_fit` packs the first
allocation at the pool base), `client->printf_buf` (64 KB, rebindable via
`C7X_MSG_SET_PRINTF_BUF`), and `client->input_buf`/`output_buf` (sized per
session from the compiled module's `tvm_dsp_io_meta`, or
`c7x_client_reserve_io()` for a module with no table). `C7X_KV_ADDR` stays
fixed too, folded into `client->staging`'s 480 MB reservation.

See [ARM Host Client Internals](#arm-host-client-internals) for the buffer
table and capacity-declaration semantics, and `c7x_compute_protocol.h` for
the wire format (`c7x_msg_infer`'s `input_dsp_addr`/`result_dsp_addr` fields
replace the old fixed `C7X_RESULT_ADDR` constant).

**Known limitation carried over from this change:** the firmware tracks the
current session's `output_buf`/`printf_buf` base as process-global state,
not per-connection -- a second concurrently-connected client would silently
redirect the first's buffers. Acceptable today (one DSP core, access already
serialised), but worth revisiting if that assumption changes.

### ARM Host Client Internals

Internal design of the ARM-side IPC client (`libc7x_arm_runtime.so`) that
backs the `C7xVirtualMachine` (Python) / `c7x::Module` (C++) APIs -- see
[Inference API Reference](../../user-guide/inference-api.md) for the public API
surface, and [Deploying and Checking the Firmware](../../user-guide/deploying-firmware.md)
for deploying and checking the firmware.

#### Component layout

```
python/tvm/contrib/c7x/
├── __init__.py             — exports C7xVirtualMachine
└── c7x_runtime.py          — Python ctypes wrapper

src/runtime/ti_dsp/firmware/c7x/arm/
├── CMakeLists.txt          — builds libc7x_arm_runtime.so + c7x_compute CLI + test binary
├── build.sh                — cross-compile + deploy script
├── include/
│   └── c7x_runtime.h       — C++ c7x::Module API (DLPack-only dependency)
└── src/
    ├── c7x_runtime.cc      — c7x::Module implementation
    ├── c7x_compute_client.cpp  — IPC client (rpmsg, staging/result DDR)
    └── c7x_compute_cli.cpp — CLI executable (links libc7x_arm_runtime.so)
```

`libc7x_arm_runtime.so` contains `c7x_compute_client`, `rpmsg_wrapper`, and
`c7x_runtime`.  The CLI binary (`c7x_compute`) links this library unchanged.

#### Per-buffer dmabufs (Mechanics and API)

Each purpose gets its own `DmaBuf` (fd + own `/dev/remoteprocN` attachment +
mmap + DSP address), synced independently via `DMA_BUF_IOCTL_SYNC` -- the
ioctl has no offset/length, so per-buffer granularity is the only lever for
not syncing far more than actually moved on every inference:

| Buffer | Allocated | Size | Notes |
|--------|-----------|------|-------|
| `client->staging` | `c7x_client_open()` | 480 MB (`C7X_STAGING_SIZE + C7X_KV_SIZE`), fixed | ELF (DLOAD) + weights (MODEL_LOAD) only -- **not** inference input tensors. Allocated first so `gen_pool_first_fit` packs it at the carveout's base, keeping `C7X_STAGING_ADDR`/`C7X_KV_ADDR` valid as fixed DSP addresses without the host needing to steer the allocator. |
| `client->printf_buf` | `c7x_client_open()` | 64 KB, fixed | DSP printf output. Rebinds the DSP's boot-time `shm_printf` target via `C7X_MSG_SET_PRINTF_BUF`, sent once right after open. |
| `client->input_buf` | `c7x_client_dyn_load()` | Declared, from `tvm_dsp_io_meta` (or `c7x_client_reserve_io()`) | Inference input tensors + a descriptor region at the front (see below). Grows (never shrinks) if a later `DYN_LOAD` needs more. |
| `client->output_buf` | `c7x_client_dyn_load()` | Declared, from `tvm_dsp_io_meta` (or `c7x_client_reserve_io()`) | Inference output tensors. Same growth rule as `input_buf`. |

KV cache tensors (`C7X_INFER_FLAG_KV_RESIDENT`) still live at the fixed
`C7X_KV_ADDR`, written directly by the DSP -- unaffected by any of the above,
since `client->staging`'s 480 MB reservation already covers that range.

#### Zero-copy strategy

| Path | Mechanism |
|------|-----------|
| **Output** | `c7x_client_infer()` returns `data` pointers directly into the mmap'd `output_buf` dmabuf.  `vm["main"]()` does one `np.copy()` for safety.  `run_nocopy()` skips the copy and returns numpy views of `output_buf`. |
| **Input (standard)** | `c7x_compute_client` copies the user buffer into `input_buf` via `memcpy`. |
| **Input (zero-copy)** | `create_input()` / `CreateInput()` allocates a tensor **inside** `input_buf`.  On the next `Run()`, the client detects that the input pointer is already within `input_buf`'s range and skips the `memcpy`. |

#### input_buf layout

```
input_buf (mmap'd dmabuf, declared capacity)
┌──────────────────────────┬──────────────────────────────┐
│  Descriptor region       │  create_input() allocations  │
│  [0 .. input_data_offset)│  [input_data_offset .. size) │
└──────────────────────────┴──────────────────────────────┘
```

The descriptor region holds the `c7x_tensor_desc` array for
`C7X_MSG_INFER_LARGE` (used when too many tensors to fit inline in the
512-byte rpmsg buffer) -- sized from the declared input count, at the front
of `input_buf` rather than "wherever there's room before the tensor data"
(the pre-per-buffer design squeezed it in just below where the ELF ended).
`c7x_client_get_input_data_offset()` returns this region's size, preventing
`create_input()` from overlapping it.

#### Capacity: declared, not grown on demand

`input_buf`/`output_buf` are sized once from the loaded module's
`tvm_dsp_io_meta` (see `tvm.contrib.c7x.io_meta`), or via
`c7x_client_reserve_io()` for a module built without one -- or one whose
table over-declares for the calling convention in use (see below). Exceeding
the declared capacity is always an error -- never silently absorbed:

- **Input** over capacity: caught host-side, before staging anything
  (`-EFBIG`).
- **Output** over capacity: only the firmware can detect it, mid-write,
  against the transmitted `result_size` -- `C7X_STATUS_ERR_SIZE` with
  `result_required` naming the capacity needed through the tensor that
  overflowed. It is not the total for the whole output set: the firmware
  stops at the first tensor that doesn't fit, so for a multi-output model
  a reserve-and-retry cycle can report a larger figure each round until
  every tensor fits.

`c7x_client_reserve_io()` is rejected once capacity is locked -- which
happens on the *first* successful use (a `CreateInput()` call, or a
completed inference that handed back output pointers), not merely on
attempting one, so a too-small reservation can still be grown and retried
on the same client without corruption.

##### When the table over-declares

`tvm_dsp_io_meta` is derived from the entry signature, which bounds capacity
over *calling conventions* rather than describing one call. The same compiled
module has two footprints: with `C7X_INFER_FLAG_KV_RESIDENT` the firmware
diverts every output past the first to `C7X_KV_ADDR`, so only the first
reaches `output_buf`.

SmolLM-135M prefill returns 61 tensors (logits + 60 KV) and declares
24,384,320 bytes of output. Driven kv-resident it needs 12,583,040. Its input
side genuinely needs 11,802,496 -- prefill must push a zeroed cache, so it
can't use the synthetic-descriptor path decode uses -- and the carveout has
33,488,896 bytes above the staging reservation. The declaration doesn't fit;
the actual use does, with ~9 MB spare.

So `c7x_client_dyn_load()` treats an unmeetable declaration as advisory:
whatever partial sizing succeeded is kept, a warning names declared vs
allocated, and the load reports success. The caller then declares its real
per-call figure with `c7x_client_reserve_io()` before the first inference.
`tests/ti-dsp-runtime/SmolLM/` does this from `metadata.json`'s `io_reserve`,
computed at compile time by `tvm.contrib.c7x.io_meta.kv_resident_output_bytes()`
and sent over the session protocol's `reserve_io` op.

This is why the buffer table above lists `c7x_client_reserve_io()` as a size
source alongside the table, rather than only as a fallback for modules built
without one.

#### Known limitation: single client only

The firmware tracks the *current* session's `output_buf`/`printf_buf`
base+size as process-global state (`g_result_dsp_addr`/`g_result_size` in
`compute_service.c`, rebindable printf target), not per-connection. A second
concurrently-connected client would silently redirect the first's output
and printf buffers. Acceptable today (one DSP core, access already
serialised by the "never two `c7x_dload` sessions on the same board"
testing rule) but worth knowing if that assumption ever changes.

#### ctypes struct (`_C7xTensorDesc`)

Python-side struct matching `c7x_tensor_desc_t` in `c7x_compute_client.h`:

```
Offset  Field        Type      Bytes
0       data         void*     8
8       data_size    size_t    8
16      ndim         int32     4
20      dtype_code   int32     4   (DLPack: 0=Int 1=UInt 2=Float)
24      dtype_bits   int32     4
28      _pad         int32     4   (alignment)
32      shape[6]     int64[6]  48
Total                          80
```

Validated at import time: `assert ctypes.sizeof(_C7xTensorDesc) == 80`.

#### Output lifetime

- `vm["main"]()`: outputs are copied to new memory before return — safe to
  hold across multiple inference calls.
- `run_nocopy()`: outputs are numpy views of `output_buf` — valid only until
  the next `run_nocopy()` call (next inference overwrites the buffer).
- C++ `OutputTensor.dl.data`: valid until the next `Module::Run()` or
  `Module::Close()`.

### C Client API

`c7x_compute_client.h` is the C library under `libc7x_arm_runtime.so`. The
`c7x_compute` CLI, `C7xVirtualMachine` and `c7x::Module` are built on it.
Applications should use the last two (see the [Inference API
Reference](../../user-guide/inference-api.md)); this API is internal and can
change between releases.

```c
#include "c7x_compute_client.h"

c7x_client_t *client = c7x_client_open();

// Dynamic module loading and inference
uint32_t handle;
c7x_client_dyn_load(client, "lib0.out", &handle);

c7x_tensor_desc_t input = { .data = my_data, .data_size = size, ... };
c7x_tensor_desc_t output;
int num_outputs;
uint64_t cycles;
c7x_client_infer(client, handle, model_id,
                 &input, 1, &output, &num_outputs, &cycles);

c7x_client_dyn_unload(client, handle);
c7x_client_close(client);
```

### The `c7x_compute` CLI

`c7x_compute` is the command-line front end to the client library, installed
with the runtime library. Only `ping`, `status` and `trace` are for checking a
board by hand (see [Checking the board](../../user-guide/deploying-firmware.md#checking-the-board));
the rest support the automated test script (`test/test_dynmod.sh`, see
[Verifying Your Deployment](../testing/verifying-deployment.md)) and the
pytest suite. Applications use `C7xVirtualMachine` or `c7x::Module` instead.

| Command | What it does |
|---------|-------|
| `ping` | Version + uptime, ~90ms Linux ready time |
| `status` | Version, uptime, job counts |
| `trace` | Dump the DSP trace buffer |
| `load` / `unload` (DLOAD) | ELF parse and relocate against the firmware's exported symbols; unload frees the module and resets pools for back-to-back cycles |
| `model-load` / `model-unload` | Load or unload a separate weights file |
| `infer` | `cg_main_dsp` in the loaded module, cycle count returned |
| `run` | load+infer+unload in a single command, JSON output |
| `profile` | Like `run`, repeated, with per-layer cycle output |
| `session-run` | Keep a module loaded and serve inference requests over stdin |


### DSP printf output

When a TVM model is compiled with `-profile-layers`, the generated code
calls `printf` during inference to emit per-layer cycle counts. On the
DSP, `printf` is redirected to a 64 KB shared memory buffer (the last
64 KB of the output buffer) via the TI RTS `add_device()` mechanism.
The host CLI reads and displays this output after each inference
completes -- no special flags or trace buffer polling required.

```bash
# From pytest:
pytest tests/ti-dsp-runtime/dsp-tests/test_clista_dsp.py \
    -v --dsp-mode=c7x_dload --use-cpp-api --profile-layers
```

The DSP's DebugP trace buffer (`trace0`) is still available for
firmware-level debug messages via `c7x_compute trace`.

### DMA-BUF exhaustion

If repeated c7x_compute invocations fail with DMA-BUF errors, the host
may be leaking DMA-BUF attachments. Ensure:
1. The host CLI discovers the correct remoteproc index (matching
   `7e000000.dsp`), not a hardcoded `/dev/remoteproc0`
2. DMA-BUF is allocated/freed by the host (`c7x_client_open/close`),
   not by UDMA init/deinit on the DSP.  The DSP-side UDMA driver
   manages DRU channels, not DMA-BUF CMA allocations.

### Dynamic Module Loading (DLOAD)

TI's C70 dynamic ELF loader handles relocation and symbol resolution at
runtime. The firmware exports 119 symbols to loaded modules (TVM runtime
API, platform functions, DMA operations, C7x kernels, MMALIB wrappers).
Key design decisions:

- DLOAD segment allocation uses `tvm_dsp_alloc`/`tvm_dsp_free` from the
  TVM DDR pool (not `memalign`) so DLOAD and inference share the same
  memory pool
- Weights can be embedded in the DLOAD module (auto-detected via
  `_binary_weights_bin_*` symbols) or loaded separately via `model-load`
- Memory pools are reset on unload to avoid fragmentation across
  back-to-back load cycles
- Module unload sequence: TIDL bridge cleanup (if present), register
  file cleanup, unload constants, then free ELF segments (ordering
  matters because the register file lives in the module's .bss and
  TIDL instances must release DMA channels before pool reset)

### UDMA Subsystem

Async DMA via DmaUtilsAutoInc3d with standalone UDMA driver in DRU
direct TR mode. The standalone UDMA driver is compiled from MCU+ SDK
source (not the prebuilt `dmautils.lib`) because the prebuilt version
uses the full UDMA driver which accesses NAVSS registers not available
in remoteproc mode.

- CLEC events 128-143 mapped to C7x events 32-47 at firmware boot
  (required for DmaUtilsAutoInc3d completion polling)
- UDMA driver (`g_udma_drv`) initialized once at boot and **shared**
  between TVM DMA tiling and TIDL.  TIDL obtains the handle via
  `appUdmaGetObj()` -> `tvm_dsp_dma_get_udma_handle()` and allocates
  its own channels from the same driver during `algInit`.
- DmaUtils context and TR memory use **static buffers** (not pool-
  allocated) so they survive `tvm_dsp_reset_pools()` between module
  load/unload cycles.
- `tvm_dsp_dma_deinit()` is NOT called at module unload.  TIDL's
  `algFree` releases its channels from the shared driver, leaving
  internal state inconsistent for `Udma_deinit`.  This matches the
  neo-tvm/PSDK approach of init-once-never-deinit.

### IPC and Host Communication

- RPMessage over virtio vrings (Linux remoteproc framework)
- Host CLI discovers correct remoteproc/rpmsg indices dynamically by
  matching device tree address `7e000000.dsp` in sysfs symlinks
- rpmsg endpoint discovery uses binary search for high device indices
  (TI rpmsg_char assigns monotonically increasing minor numbers)
- 64-bit TSC cycle counter for inference timing (32-bit wraps at ~4.3s)
- Host uses DMA-BUF with `RPROC_IOC_DMA_BUF_ATTACH` for shared memory;
  the rproc fd must stay open for the lifetime of the mapping
- `c7x_compute run` performs load+infer+unload atomically in a single
  RPMessage/DMA connection, returning JSON for deterministic parsing
- The DSP-side service loop runs in the main task context, not a
  dedicated task -- spawning it as a separate task hits a
  `TaskSupport_setupTaskStack` assertion on C7x

## Related Documentation

- [Firmware Design Deep-Dive](design-deep-dive.md) — System architecture, protocol specification, memory layout, DLOAD internals
- [Deploying and Checking the Firmware](../../user-guide/deploying-firmware.md) — Deploy, check and recover a board
- [Inference API Reference](../../user-guide/inference-api.md) — Public API surface
