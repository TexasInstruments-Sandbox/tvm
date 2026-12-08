# Running a Model on the Board

A compiled model runs on the board itself. The board's Arm Linux side loads
the `lib0.out` module into the DSP and runs it there, over a local IPC channel;
there is no remote connection from the dev host. So the flow is: compile on the
dev host, copy the module to the board, and run it from a Python or C++ program
on the board.

Before running a model, the board needs:

- the `c7x_compute` firmware and the Arm runtime library, from the same build
  (see [Deploying and Checking the Firmware](deploying-firmware.md));
- the inference API: on BeagleY-AI the board `.deb` installs it, on AM67A and
  AM62D the `ti_tvm` (aarch64) wheel does (`pip install` it on the board).

To check a model without a board, compile it for host emulation instead
(`compile_for_device="pc"`) and run it on the dev host with
`tvm.contrib.c7x.run_host`; see [Compiling with
`compile_model`](compile-model.md#devices).

## Choose an API

| API | Use it for | Example |
| --- | ---------- | ------- |
| Python: `tvm.contrib.c7x.C7xVirtualMachine` | Most applications. `vm["main"](array)` with numpy arrays in and out | YOLO26 detection (`yolo26_board_runner.py`), and `tvm_example.py` below |
| C++: `c7x::Module` (`c7x_runtime.h`) | A native application with no Python on the board | ResNet-18 classification (`resnet18_board_runner.cpp`) |

Both have the same call model (load a module, call `main`, read the outputs),
and both have a zero-copy option for inputs and outputs. Their output
lifetimes differ: Python's `vm["main"]` returns copies, while C++ outputs point
into the DSP's result buffer until the next call. See the [Inference API
Reference](inference-api.md) for both, and [Examples](examples.md) for the two
runnable examples.

## Running a `compile_model` artifact

`compile_model` writes `lib0.out.c7x_dload` for the board (see [Compiling with
`compile_model`](compile-model.md)). On the board, load it with
`C7xVirtualMachine`:

```python
import numpy as np
from tvm.contrib.c7x import C7xVirtualMachine

x = np.load("input.npy").astype("float32")
with C7xVirtualMachine("model-artifacts/model/lib0.out.c7x_dload") as vm:
    out = vm["main"](x)      # one numpy array, or a list for several outputs
print(out.shape, vm.last_cycles)
```

`python/tvm/ti_example/tvm_example.py` does both halves for the models in its
`config.yaml`: run it with `--compile` on the dev host, copy the directory and
its `model-artifacts/` to the board, and run it with `--infer` there. On the
board it picks the board artifact and runs it with `C7xVirtualMachine`; on the
dev host it runs the host-emulation one. See [Building with
`build_tvm.sh`](build-script.md#3-validation) for the YAMNet walkthrough.
