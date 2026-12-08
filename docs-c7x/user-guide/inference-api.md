# Inference API Reference: `C7xVirtualMachine` / `c7x::Module`

Arm-side inference API for TVM `c_static_lib` modules running on the C7x DSP.
It uses the same call syntax as `relax.VirtualMachine`, in both Python and
C++, and routes inference to the DSP via the `c7x_compute` IPC service.

The C++ API is a direct mirror of the Python one, so this single document
covers both. For which to use, and how a compiled model gets to the board, see
[Running a Model on the Board](running-on-board.md).

**Runs on the board, not the dev host.** Both APIs talk to the DSP over the
board's local rpmsg IPC channel, so your Python/C++ process must run on the
ARM Linux side of the target board (AM67A, BeagleY-AI or AM62D) itself — it cannot
connect to a board remotely over the network. Compile/quantize the model on
your dev host (see [Compiling with `compile_model`](compile-model.md)), then copy the compiled artifact (`lib0.out`) to the board to
run inference.

**Prerequisites:**
- `c7x_compute` firmware already running on the DSP (check with
  `c7x_compute ping` on the board)
- `libc7x_arm_runtime.so` installed on the board — the BeagleY-AI `.deb`
  (see [Setting Up the BeagleY-AI Board](beagley-ai-setup.md#deploying-without-the-test-run)),
  the `ti_tvm` (aarch64) wheel on AM67A and AM62D (see [Building with
  `build_tvm.sh`](build-script.md)), or the native cross-compile/scp flow in
  [Deploying and Checking the Firmware](deploying-firmware.md). [Locating Library and Header
  Paths](#locating-library-and-header-paths) below covers resolving where
  either flow put the `.so`/header, for building your own application
  against these APIs.

---

## Python API

**Import:**

```python
from tvm.contrib.c7x import C7xVirtualMachine
```

### Standard usage

The same call syntax as `relax.VirtualMachine` on CPU, with numpy arrays in
and out:

```python
import numpy as np
from tvm.contrib.c7x import C7xVirtualMachine

vm = C7xVirtualMachine("/models/resnet18.out")
inp = np.random.randn(1, 3, 224, 224).astype("float32")
out = vm["main"](inp)        # a numpy array (a list of them for several outputs)
print(out.argmax())

vm.close()
```

Inputs are numpy arrays, or anything with a `.numpy()` method such as a TVM
tensor. Outputs are owned numpy copies, valid across later calls. Unlike
`relax.VirtualMachine`, they are not TVM tensors: the board runtime has no TVM
runtime, so there is no `.numpy()` to call on them.

Context manager form (recommended for scripts):

```python
with C7xVirtualMachine("/models/resnet18.out") as vm:
    out = vm["main"](inp)
```

### Zero-copy outputs: `run_nocopy()`

`vm["main"]()` copies outputs from result DDR into new numpy arrays (safe
across multiple calls).  `run_nocopy()` returns numpy views directly into the mmap'd
result buffer — no copy — but they are **only valid until the next
`run_nocopy()` call**:

```python
out_np = vm.run_nocopy(data)   # numpy array, zero-copy
process(out_np)                # must finish before the next run_nocopy() call
```

### Zero-copy inputs: `create_input()`

Pre-allocate an input inside the staging DDR buffer.  It is a numpy array
backed by that buffer; writing to it in place skips the staging `memcpy` on
the next inference call:

```python
staging = vm.create_input((1, 3, 224, 224), "float32")  # backed by staging DDR
staging[:] = frame          # writes directly to staging buffer
out = vm["main"](staging)   # no input copy
```

The array is valid until `close()` is called. Assign into it (`staging[:] =`),
don't rebind the name: `staging = frame` would drop the staging buffer.  Multiple inputs can be
pre-staged; each call to `create_input()` advances the allocation offset by the
tensor size (aligned to 64 bytes).

### Properties

```python
vm.last_cycles   # DSP TSC cycle count from the most recent inference (int)
vm.is_loaded     # True if the module is currently loaded on the DSP (bool)
```

### Constructor

```python
C7xVirtualMachine(module_path, so_path="libc7x_arm_runtime.so")
```

- `module_path`: path to `lib0.out` (the TVM c_static_lib dynmod)
- `so_path`: name or path of `libc7x_arm_runtime.so`. A bare name (the
  default) first checks the wheel's own bundled copy
  (`tvm.data.ti_dsp.paths.find_c7x_arm_runtime_so()`), then falls back to
  `ctypes.util.find_library` + `LD_LIBRARY_PATH` -- so a BeagleY-AI `.deb`
  install, a `ti_tvm` (aarch64) wheel install and an `arm/build.sh deploy`
  all need no override (pass an explicit absolute path to skip the lookup).

Connection to the DSP is established lazily on the first call to `vm["main"]`
or `create_input()`.

---

## C++ API

**Header:**
`c7x_runtime.h` (`src/runtime/ti_dsp/firmware/c7x/arm/include/c7x_runtime.h`
in the source tree)
— installed to `/usr/include/c7x/` by the BeagleY-AI `.deb`, but not
deployed by `./build.sh deploy`; otherwise resolve it from the
`ti_tvm` (aarch64) wheel or the source tree, see
[Locating Library and Header Paths](#locating-library-and-header-paths)

No TVM runtime dependency — only DLPack is required, so this header can be
used from any C++ application on the board.

### Standard usage

Outputs are zero-copy: `OutputTensor.dl.data` points into the result DDR
buffer, unlike Python's `vm["main"]`, which copies.

```cpp
#include "c7x_runtime.h"

// Load module — throws std::runtime_error on failure
auto vm = c7x::Module::Load("/models/resnet18.out");

// Single-input convenience
c7x::OutputTensor out = vm.Run(&input_dl_tensor);
// out.dl.data → pointer into result DDR, valid until next Run() or Close()

// Multi-input convenience
std::vector<c7x::OutputTensor> outs = vm.Run({&in0, &in1});
```

### Function dispatch (mirrors TVM C++ Module)

```cpp
c7x::OutputTensor outputs[8];
int num_outputs = 0;
const DLTensor* inputs[] = { &dl_tensor };

auto fn = vm["main"];
int rc = fn(inputs, 1, outputs, &num_outputs);
// rc == 0 on success; outputs[0..num_outputs-1] are valid
```

### Zero-copy inputs

```cpp
int64_t shape[] = {1, 3, 224, 224};
DLDataType float32 = {kDLFloat, 32, 1};
DLTensor* inp = vm.CreateInput(shape, 4, float32);  // data in staging DDR
memcpy(inp->data, my_data, nbytes);
auto out = vm.Run(inp);  // no staging memcpy
```

`CreateInput` returns `nullptr` if the staging buffer is full or the module is
not loaded.  Supports up to `kMaxInputs` (128) pre-staged tensors.

### Class reference

```cpp
namespace c7x {

struct OutputTensor {
    DLTensor dl;        // data → result DDR (zero-copy); valid until next Run/Close
    int64_t  _shape[6]; // shape storage (dl.shape → this)
    size_t   data_size; // byte size of the output
};

class Module {
public:
    static Module Load(const std::string& lib0_path);  // throws on failure

    ~Module();
    Module(Module&&) noexcept;
    Module& operator=(Module&&) noexcept;
    Module(const Module&) = delete;

    struct Function {
        int operator()(const DLTensor* const* inputs, int num_inputs,
                       OutputTensor* outputs, int* num_outputs) const;
    };

    Function                       operator[](const std::string& name);
    OutputTensor                   Run(const DLTensor* input);
    std::vector<OutputTensor>      Run(const std::vector<const DLTensor*>& inputs);

    DLTensor* CreateInput(const int64_t* shape, int ndim, DLDataType dtype);
    void*     StagingBuffer(size_t* size_out = nullptr) const;
    void      Close();
};

} // namespace c7x
```

---

## Memory and lifetime rules

Getting these wrong is the most common source of bugs — outputs and
pre-staged inputs are views into shared DDR, not independent allocations:

| API | Valid until |
|-----|-------------|
| Python `vm["main"](...)` output | Not time-limited — an owned numpy copy. |
| Python `vm.run_nocopy(...)` output | The **next** inference call (no copy — a numpy view of `output_buf`). |
| C++ `Run(...)` / `vm["main"]` output (`OutputTensor.dl.data`) | The **next** `Run()` call, or `Close()` (no copy). |
| `vm.create_input(...)` / C++ `CreateInput(...)` buffer | `vm.close()` / `Close()`. |

If you need output data to outlive the next inference call, copy it
yourself (e.g. `memcpy(my_buf, out.dl.data, out.data_size)` in C++, or use
`vm["main"](...)` instead of `run_nocopy()` in Python).

---

## Locating Library and Header Paths

`libc7x_arm_runtime.so` and `c7x_runtime.h` (used by both APIs above) are
installed on the board by the BeagleY-AI `.deb`, the `ti_tvm` (aarch64)
wheel, or a native deploy (`arm/build.sh deploy`, i.e. cross-compile + scp +
`ldconfig`) -- see [Deploying and Checking the
Firmware](deploying-firmware.md#checking-the-board) for how to confirm a
deploy works before building against it. This
section is only about resolving *where those files ended up* afterwards,
for building your own application against the API -- not about the
build/deploy step itself.

**BeagleY-AI `.deb` install:** the package puts `libc7x_arm_runtime.so` in
`/usr/lib/aarch64-linux-gnu/` (registered with the dynamic loader),
`c7x_runtime.h` and its DLPack header in `/usr/include/c7x/`, and the Python
module in `/usr/lib/python3/dist-packages/`. A C++ build passes
`-I/usr/include/c7x` and links with `-lc7x_arm_runtime`; the lookups below
return those paths too.

**Wheel install (j722s):** `pip install ti_tvm` on the board unpacks
`libc7x_arm_runtime.so`, `c7x_runtime.h`, and this Python module into
site-packages. The Python API's `so_path` already resolves this
automatically (see Constructor above); a C++ build, or anything linking
against the `.so` directly, has to resolve both paths itself instead of
assuming a system install:

```bash
python3 -c "from tvm.data.ti_dsp.paths import find_c7x_include_dir; \
    print(find_c7x_include_dir())"
python3 -c "from tvm.data.ti_dsp.paths import find_c7x_arm_runtime_so; \
    print(find_c7x_arm_runtime_so())"
```

Given an absolute `so_path`, `ctypes.CDLL()` (used by the Python API) loads
the `.so` from it directly, so no `ldconfig` step is needed. The default bare
name goes through the dynamic loader, which finds the `.deb`'s copy and the
`/usr/local/lib` one that `arm/build.sh deploy` registers. A C++ build should pass the
include dir as `-I` and either link against the resolved `.so` path
directly or `dlopen()` it at runtime. `find_c7x_include_dir()` returns
`None` outside a wheel or `.deb` install (e.g. in a source checkout, where the
header and DLPack live in two separate source-tree directories instead
of one merged `include/`) — callers should fall back to those paths in
that case, as `examples/run_resnet18_classification.py`
(`tests/ti-dsp-runtime/examples/run_resnet18_classification.py` in the
source tree) does.

---

## Examples

[Examples: YOLO26 & ResNet-18](examples.md) has full runnable examples
for both APIs:

- Python: YOLO26 object detection on BeagleY-AI or AM67A --
  `run_yolo26_detection.py` compiles and deploys the model from the dev
  host, and `yolo26_board_runner.py` is the board-side script that
  actually calls `C7xVirtualMachine`.
- C++: ResNet-18 classification -- `run_resnet18_classification.py`
  compiles and cross-compiles from the dev host, and
  `resnet18_board_runner.cpp` is the board-side program that calls
  `c7x::Module` directly, built on the small shared
  `c7x_infer.h` (`tests/ti-dsp-runtime/examples/common/c7x_infer.h` in
  the source tree) helper library.
