# Compiling a Model

Compilation runs on the dev host and turns a model into one of two artifacts:

- **`lib0.out`** (`c7x_dload`): a relocatable C7x ELF for the board, loaded by
  the firmware's DLOAD and run through the [Inference API](inference-api.md)
  (see [Running a Model on the Board](running-on-board.md)).
- **`cg_dsp`** (`c7x_host`): an x86 executable that runs the same generated
  code in TI's C7x host emulation, with no board.

Under the hood every model takes the same route: import into a Relax
`IRModule`, `relax.build` with the `c_static_lib` target to generate C source
and a weights file, then a native build with the TI toolchain:

```mermaid
flowchart TD
    O["ONNX model"] --> A["Relax IRModule"]
    P["PyTorch model<br/>(float32, or PT2E-quantized)"] --> A
    A --> B["relax.build(mod, target)<br/>c_static_lib -mcpu=c7x [-mmalib=1]"]
    B --> C["lib0.c / devc.c / weights.bin"]
    C --> D["cl7x + lnk7x --dynamic=lib"]
    C --> E["g++ + TI C7000 Host Emulation library"]
    D --> F["lib0.out (c7x_dload)<br/>runs on the board"]
    E --> G["cg_dsp (c7x_host)<br/>runs on the dev host"]
```

## Choose a path

There are two ways to drive that route. Pick by the model you have and how much
of it you want to control:

| Path | Use it for | Model input | You write |
| ---- | ---------- | ----------- | --------- |
| [`compile_model`](compile-model.md) | Compiling a model to run: one call builds the board and host artifacts, with optional TIDL offload | An ONNX file, or a Relax `IRModule` you have already imported | Build options (`tidl`, `mmalib`, ...). The target string is built for the board |
| [`relax.build` (lower level)](compile-relax-build.md) | Compiler work, PyTorch and PT2E-quantized models, and the test suites and examples | A PyTorch model you import yourself | The target string and the build steps, or the test harness helpers that wrap them |

- **`compile_model`** ships in the `ti_tvm` (x86) wheel, and it is what
  `python/tvm/ti_example/tvm_example.py` uses. It is the only path with TIDL
  offload. It does not quantize: an ONNX model is compiled as it is, and for
  TIDL offload, TIDL quantizes the offloaded subgraphs with your calibration
  data.
- **The `relax.build` path** is the one the PyTorch flow in this repo uses:
  [PT2E quantization](quantization.md) for MMALIB offload, the
  [YOLO26 and ResNet-18 examples](examples.md), and the pytest suites. Its
  helpers in `tests/ti-dsp-runtime/dsp-cpp/dsp_utils.py` are test harness code,
  not part of the wheel.

A PyTorch model can also go through `compile_model`: import it to Relax
yourself and pass it as `mod`. See [PyTorch models](compile-model.md#pytorch-models).

## Shared reference

- [Target Attributes Reference](compile-relax-build.md#target-attributes-reference):
  what each `c_static_lib` target attribute does. `compile_model` sets them for
  you; the [board defaults](compile-model.md#target-string) list which.
- [Firmware manifest check](compile-model.md#firmware-manifest-check): how
  `compile_model` checks a `c7x_dload` build against the firmware it will run on.
