#!/usr/bin/env python3
# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
"""
A compact, config-driven example that shows how to compile ONNX models for
the TI C7x DSP via the Relax pipeline, and run inference on the resulting
artifacts.

Usage
-----
    # Inference (default) using every model in config.yaml
    python tvm_example.py

    # Compile all models (must be run on x86, not on the target board)
    python tvm_example.py --compile

    # Restrict to specific models
    python tvm_example.py --compile --models yamnet
"""

import os
import platform
import sys
from datetime import datetime

import numpy as np

from tvm_utils import (
    parse_args,
    validate_environment,
    load_and_validate_config,
    get_model_io,
    load_input_frame,
    apply_input_override,
    infer_onnx_shapes,
    compare_outputs,
    save_model_io,
)


# ===========================================================================
# Compile
# ===========================================================================


def compile_model(model_name: str, targets: list, info: dict, args) -> bool:
    """
    Compile one model for the devices in `targets` (["pc"], ["evm"] or both) via
    tvm.contrib.c7x.compile.compile_model and store artifacts under
    <artifacts_path>/<model_name>/.
    """
    from tvm.contrib.c7x.compile import compile_model 


    artifacts_dir = os.path.join(args.artifacts_path, model_name)
    os.makedirs(artifacts_dir, exist_ok=True)

    # Passed to the compile library unchanged; it interprets every key.
    options = info["compile_options"]
    board = info["board"]
    if args.verbose:
        print(f"[INFO] [{model_name}] Compile options: {options}")

    # Run ONNX shape inference first; the inferred copy lives in the artifacts
    # directory so the source model is not modified.
    print(f"[INFO] [{model_name}] Running ONNX shape inference")
    model_path = infer_onnx_shapes(info["path"], os.path.join(artifacts_dir, "model_shaped.onnx"))

    try:
        input_details = apply_input_override(get_model_io(model_path)[0], info)
    except ValueError as e:
        print(f"[ERROR] [{model_name}] {e}")
        return False

    # The model's inputs double as TIDL calibration data (used only when
    # compile_options enables TIDL; the library picks the frame count).
    calib = [load_input_frame(src, input_details, i) for i, src in enumerate(info["inputs"])]
    # One {input_name: array} dict per frame.
    calib = [{d["name"]: arr for d, arr in zip(input_details, frame)} for frame in calib]

    print(f"[INFO] [{model_name}] Compiling {info['path']} for target={','.join(targets)!r}")
    try:
        ok = compile_model(
            platform=board,
            compile_for_device=targets,
            compile_options=options,
            artifacts_dir=artifacts_dir,
            calibration_input_list=calib,
            model_path=model_path,
            input_shape_dict={d["name"]: d["shape"] for d in input_details},
        )
    except Exception as e:
        print(f"[ERROR] [{model_name}] Compilation failed for target={','.join(targets)!r}: {e}")
        return False
    if not ok:
        print(f"[ERROR] [{model_name}] Compilation failed for target={','.join(targets)!r}")
        return False

    # Save model I/O cache alongside the artifacts (with any input override
    # applied, so inference sees the shapes the model was compiled with).
    save_model_io(model_path, input_details, artifacts_dir)

    print(f"[INFO] [{model_name}] Artifacts written to: {artifacts_dir}")
    return True


# ===========================================================================
# Infer
# ===========================================================================


def infer_model(model_name: str, info: dict, args) -> dict:
    """
    Run inference for one model on every frame in `info["inputs"]` using
    previously compiled artifacts and return
    {"frame_<i>": {output_name: ndarray}}.
    """
    target = "evm" if platform.machine() == "aarch64" else "pc"
    artifacts_dir = os.path.join(args.artifacts_path, model_name)

    input_details, output_details = get_model_io(info["path"], save_details=False, output_base=artifacts_dir)
    try:
        input_details = apply_input_override(input_details, info)
    except ValueError as e:
        print(f"[ERROR] [{model_name}] {e}")
        return {}
    frames = [load_input_frame(src, input_details, i) for i, src in enumerate(info["inputs"])]

    if args.verbose:
        print(f"[INFO] [{model_name}] Infer target: {target}, {len(frames)} frame(s), "
              f"{len(input_details)} input(s)")

    def as_list(out):
        return list(out) if isinstance(out, (list, tuple)) else [out]

    frame_outputs = []
    if target == "evm":
        module_path = os.path.join(artifacts_dir, "lib0.out.c7x_dload")
        if not os.path.isfile(module_path):
            print(f"[ERROR] [{model_name}] Missing {module_path}. Compile with --target evm first.")
            return {}

        from tvm.contrib.c7x import C7xVirtualMachine

        cycles = []
        wall_ms = []
        with C7xVirtualMachine(module_path) as vm:
            for frame in frames:
                t0 = datetime.now()
                out = vm.run_nocopy(*frame)
                wall_ms.append((datetime.now() - t0).total_seconds() * 1e3)
                # Copy out of the DDR view: it is only valid until the next run.
                frame_outputs.append([np.array(o) for o in as_list(out)])
                cycles.append(vm.last_cycles)
        print(f"[INFO] [{model_name}] Avg DSP cycles over {len(cycles)} frame(s): "
              f"{sum(cycles) // len(cycles):,}")
        print(f"[INFO] [{model_name}] Avg wall-clock inference time over {len(wall_ms)} frame(s): "
              f"{sum(wall_ms) / len(wall_ms):.3f} ms")
    else:
        executable = os.path.join(artifacts_dir, "cg_dsp.c7x_host")
        if not os.path.isfile(executable):
            print(f"[ERROR] [{model_name}] Missing {executable}. Compile with --target pc first.")
            return {}

        from tvm.contrib.c7x import run_host

        working_dir = os.path.join(args.artifacts_path, "run", model_name)

        elapsed = []
        for frame in frames:
            t0 = datetime.now()
            out = run_host(executable, *frame, working_dir=working_dir)
            elapsed.append((datetime.now() - t0).total_seconds() * 1e3)
            frame_outputs.append(as_list(out))
        print(f"[INFO] [{model_name}] Host emulation avg wall-clock time over "
              f"{len(elapsed)} frame(s): {sum(elapsed) / len(elapsed):.2f} ms")

    outputs = {}
    for i, outs in enumerate(frame_outputs):
        if len(outs) != len(output_details):
            print(f"[ERROR] [{model_name}] Frame {i}: got {len(outs)} output(s), "
                  f"model has {len(output_details)}")
            return {}
        outputs[f"frame_{i}"] = {d["name"]: o for d, o in zip(output_details, outs)}

    # Save inference outputs under args.output_path and compare frame 0 with
    # the reference outputs, if present.
    if args.output_path:
        save_dir = os.path.join(args.output_path, model_name, "python")
        os.makedirs(save_dir, exist_ok=True)
        for frame_name, frame_output in outputs.items():
            for out_name, arr in frame_output.items():
                fname = f"{frame_name}_{out_name}.bin".replace("/", "_")
                arr.astype(np.float32).tofile(os.path.join(save_dir, fname))
        print(f"[INFO] [{model_name}] Outputs saved to {save_dir}")
    compare_outputs(model_name, outputs["frame_0"], info["ref_outputs"])

    return outputs


# ===========================================================================
# Main
# ===========================================================================


def main():
    args = parse_args()

    if not validate_environment(args):
        sys.exit(1)

    config = load_and_validate_config(
        args.config, args.board, args.models, board_explicit=args.board_explicit)

    # Explicit CLI flags override config.yaml (global and per-model).
    for info in config["models"].values():
        if args.disable_tidl_offload:
            info["compile_options"]["tidl"] = False
        if args.disable_mmalib:
            info["compile_options"]["mmalib"] = False

    boards = {name: info["board"] for name, info in config["models"].items()}
    print(f"\nRunning {len(boards)} model(s) (board per model): {boards}\n")

    all_ok = True
    for model_name, info in config["models"].items():
        print("\n" * 2 + f"--- {model_name} " + "-" * max(0, 60 - len(model_name)) + "\n" * 2)
        if args.compile:
            all_ok &= compile_model(model_name, args.target, info, args)
        else:
            result = infer_model(model_name, info, args)
            all_ok &= bool(result)

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
