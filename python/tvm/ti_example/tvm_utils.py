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
Utility functions for tvm_example.py: argument parsing & validation, build-
environment validation, config loading (global options merged w/ per-model
overrides), input loading, and ONNX I/O introspection.
"""

import argparse
import math
import os
import platform
import shutil
import sys
import urllib.error
import urllib.request
from typing import Optional

import numpy as np
import yaml

# ===========================================================================
# Default models (downloaded on first use when missing)
# ===========================================================================

MODEL_LIST_DEFAULT = {
    "yamnet.onnx": "https://software-dl.ti.com/jacinto7/esd/modelzoo/audioai/models/onnx/yamnet.onnx",
}


def _open_url(url, timeout=15):
    """Open `url`; if a configured proxy returns a gateway error (e.g. it cannot
    resolve an internal host), retry once connecting directly."""
    try:
        return urllib.request.urlopen(url, timeout=timeout)
    except urllib.error.URLError as e:
        # HTTPError is a URLError subclass; only gateway errors implicate the proxy
        if not urllib.request.getproxies() or (
                isinstance(e, urllib.error.HTTPError) and e.code not in (502, 503, 504)):
            raise
        print(f"\n[WARN] Request via proxy failed ({e.reason}); retrying without proxy")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(url, timeout=timeout)


def download_file(url, destination):
    """Download `url` to `destination` (via a temp file, so a failed download
    never leaves a truncated model behind). Returns True on success."""
    temp_destination = destination + ".tmp"
    try:
        with _open_url(url) as response:
            status = getattr(response, "status", 200)
            if status != 200:
                print(f"[ERROR] Download failed. HTTP Status: {status}")
                return False
            total_size = int(response.headers.get("Content-Length", -1))
            downloaded = 0
            last_pct = -1
            with open(temp_destination, "wb") as f:
                while True:
                    chunk = response.read(8192)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    pct = int(min(downloaded / total_size * 100, 100)) if total_size > 0 else -1
                    if pct != last_pct and pct >= 0:  # one update per percent, not per chunk
                        print(f"Progress: {pct}%", end="\r")
                        last_pct = pct

        if total_size > 0 and os.path.getsize(temp_destination) != total_size:
            print("\n[ERROR] Downloaded file size does not match expected size. "
                  "File may be corrupted.")
            os.remove(temp_destination)
            return False

        os.replace(temp_destination, destination)
        return True
    except urllib.error.HTTPError as e:
        print(f"\n[ERROR] HTTP Error occurred: {e.code} - {e.reason}")
    except urllib.error.URLError as e:
        print(f"\n[ERROR] Network/URL Error occurred: {e.reason}")
    except TimeoutError:
        print("\n[ERROR] The connection timed out.")
    except Exception as e:
        print(f"\n[ERROR] An unexpected error occurred: {e}")

    if os.path.exists(temp_destination):
        os.remove(temp_destination)
    return False


def setup_model(model_file_name, model_parent_dir):
    """Download a default model into `model_parent_dir`, at the path the config
    names, so users don't have to fetch it by hand."""
    name = os.path.splitext(model_file_name)[0]
    print(f"\n[INFO] Default model '{name}' not found; downloading it ...")
    os.makedirs(model_parent_dir, exist_ok=True)
    save_path = os.path.join(model_parent_dir, model_file_name)
    if download_file(MODEL_LIST_DEFAULT[model_file_name], save_path):
        print(f"\n[INFO] Model downloaded to {save_path}")
        return True
    print("\n[ERROR] Model could not be downloaded.")
    return False


# ===========================================================================
# Argument parsing & validation
# ===========================================================================

_VALID_TARGETS = ("pc", "evm")


def parse_args():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Relax + C7x DSP example")
    parser.add_argument("-c", "--compile", action="store_true", help="Compile model(s)")
    parser.add_argument("-i", "--infer", action="store_true",
                        help="Run inference using existing artifacts")
    parser.add_argument("-x", "--config", type=str, default=os.path.join(script_dir, "config.yaml"),
                         help="Path to config YAML. Default: <script_dir>/config.yaml")
    parser.add_argument("-m", "--models", nargs="*", type=str, default=None,
                         help="Only run these model keys from the config. Default: all")
    parser.add_argument("-a", "--artifacts-path", type=str,
                         default=os.path.join(script_dir, "model-artifacts"),
                         help="Base directory to read/write compiled artifacts")
    parser.add_argument("-o", "--output-path", type=str,
                         default=os.path.join(script_dir, "outputs"),
                         help="Base directory to save inference outputs")
    parser.add_argument("--board", default=None,
                         help="Board to compile for: j722s, beagley-ai or am62d. "
                              "Default: $BOARD, else j722s")
    parser.add_argument("--target", default="pc,evm",
                         help="Device(s) to compile for: 'pc' (x86 host emulation), "
                              "'evm' (the board), or both as 'pc,evm'. Default: pc,evm")
    parser.add_argument("-dt", "--disable-tidl-offload", action="store_true",
                        help="Force tidl=false for every model, overriding config.yaml")
    parser.add_argument("-dm", "--disable-mmalib", action="store_true",
                        help="Force mmalib=false for every model, overriding config.yaml")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print extra debug info")
    args = parser.parse_args()

    # --- validation -------------------------------------------------------
    if args.compile and args.infer:
        print("[WARN] --compile and --infer both given; running compile only.")
        args.infer = False
    if not args.compile and not args.infer:
        print("[WARN] --compile and --infer both absent; running infer only.")
        args.infer = True  # default action

    if args.compile and platform.machine() == "aarch64":
        print("[ERROR] Compilation is not supported on aarch64. Run --compile on an x86 host.")
        sys.exit(1)

    args.target = [t.strip() for t in args.target.split(",")]
    if any(t not in _VALID_TARGETS for t in args.target) or \
            len(args.target) != len(set(args.target)):
        print("[ERROR] Invalid --target. Use 'pc', 'evm' or 'pc,evm'.")
        sys.exit(1)

    if not os.path.isfile(args.config):
        print(f"[ERROR] Config file not found: {args.config}")
        sys.exit(1)

    # Relative paths would be resolved against CMake's directory, not the cwd.
    args.artifacts_path = os.path.abspath(args.artifacts_path)
    if args.output_path:
        args.output_path = os.path.abspath(args.output_path)

    args.board_explicit = args.board is not None
    # compile_model checks the board name.
    args.board = args.board or os.environ.get("BOARD", "j722s")

    return args


# ===========================================================================
# Environment variable validation
# ===========================================================================


def validate_environment(args) -> bool:
    """
    Check that the environment is set up correctly for the requested action.

    - compile: needs TI_CGT_C7000_PATH (TI C7000 Host Emulation library, used
      by build_dsp_c7x_host) and `cmake` on PATH (used by both
      build_dsp_c7x_host and build_dsp_dynmod).
    - infer on evm: needs libc7x_arm_runtime.so resolvable (either
      bundled with the installed wheel, or on the loader's search path).
    """
    ok = True

    if args.compile:
        if not os.environ.get("TI_CGT_C7000_PATH"):
            print("[ERROR] TI_CGT_C7000_PATH is not set.")
            print("[ERROR] Set it to the TI C7000 CGT installation path, e.g.:")
            print("[ERROR]   export TI_CGT_C7000_PATH=$HOME/ti/ti-cgt-c7000_6.2.0.LTS/")
            ok = False
        if shutil.which("cmake") is None:
            print("[ERROR] cmake is not on PATH; required to build DSP artifacts.")
            ok = False

    if args.infer and platform.machine() == "aarch64":
        so_path = None
        try:
            from tvm.data.ti_dsp.paths import find_c7x_arm_runtime_so

            so_path = find_c7x_arm_runtime_so()
        except Exception:
            pass
        if so_path is None:
            import ctypes.util

            so_path = ctypes.util.find_library("c7x_arm_runtime")
        if so_path is None:
            print("[ERROR] libc7x_arm_runtime.so could not be located.")
            print("[ERROR] Install the ti_tvm (aarch64) wheel, or point "
                  "LD_LIBRARY_PATH at a directory containing it.")
            ok = False
        elif args.verbose:
            print(f"[INFO] libc7x_arm_runtime.so: {so_path}")

    return ok


# ===========================================================================
# Config validation and loading
# ===========================================================================


def _split_list(value):
    """Turn 'a, b c' or ['a','b c'] into ['a', 'b', 'c']."""
    if isinstance(value, str):
        return [tok for chunk in value.split(",") for tok in chunk.split() if tok.strip()]
    return list(value)


def _resolve_path(path, base_dir):
    return path if os.path.isabs(path) else os.path.abspath(os.path.join(base_dir, path))


def load_and_validate_config(config_path: str, board: str, model_filter=None,
                             board_explicit: bool = False) -> dict:
    """
    Load config.yaml, validate its structure, and return the models (limited to
    `model_filter`, if given). Each returned model has a `board`, which
    compile_model checks.

    The board of a model is, in order of precedence: `board` if `board_explicit`
    (i.e. --board was given), the model's own `board:`, the top-level `board:`,
    else `board` (--board / $BOARD / j722s default). `board` is a field of the
    config, not a `compile_options` key.

    Per-model `compile_options` are merged on top of the top-level (global)
    `compile_options` -- i.e. a model-specific key always overrides the
    global value for that key, but any global key the model doesn't
    override is still applied.
    """
    with open(config_path) as f:
        try:
            config = yaml.safe_load(f)
        except yaml.YAMLError as e:
            print(f"[ERROR] Invalid YAML in {config_path}: {e}")
            sys.exit(1)

    if not config or "models" not in config or not config["models"]:
        print(f"[ERROR] {config_path} does not define any 'models'")
        sys.exit(1)

    global_compile_opts = config.get("compile_options") or {}
    if "board" in global_compile_opts:
        print(f"[ERROR] {config_path}: 'board' is not a compile_options key; "
              "set it at the top level (or per model) instead")
        sys.exit(1)
    # `mmalib` / `tidl_kernels` are deliberately not defaulted here (config.yaml
    # sets them): left unset, the compile library takes them from the firmware
    # manifest (else the board default).
    global_compile_opts.setdefault("tidl", False)
    config_dir = os.path.dirname(os.path.abspath(config_path))

    validated_models = {}
    for name, info in config["models"].items():
        if model_filter and name not in model_filter:
            continue

        # --- board: --board, else per-model, else global, else default ---
        if "board" in info.get("compile_options", {}):
            print(f"[ERROR] Model '{name}': 'board' is not a compile_options key; "
                  "set it on the model instead. Skipping.")
            continue
        model_board = board
        if not board_explicit:
            model_board = info.get("board") or config.get("board") or board
        info["board"] = model_board

        # --- model path -------------------------------------------------
        if "path" not in info:
            print(f"[ERROR] Model '{name}': missing 'path'. Skipping.")
            continue
        info["path"] = _resolve_path(info["path"], config_dir)
        if not os.path.isfile(info["path"]) or not info["path"].endswith(".onnx"):
            if os.path.basename(info["path"]) in MODEL_LIST_DEFAULT:
                if not setup_model(os.path.basename(info["path"]), os.path.dirname(info["path"])):
                    print(f"[ERROR] Default model '{name}': '{info['path']}' "
                          "could not be set up. Skipping.")
                    continue
            else:
                print(f"[ERROR] Model '{name}': '{info['path']}' is not a valid .onnx file. "
                      "Skipping.")
                continue

        # --- input shape override (optional) -----------------------------
        # Input names and shapes are read from the ONNX file. `input_name` /
        # `input_shape` only override one input (e.g. to pin a dynamic dim).
        if ("input_name" in info) != ("input_shape" in info):
            print(f"[ERROR] Model '{name}': 'input_name' and 'input_shape' must be given "
                  "together. Skipping.")
            continue
        if "input_shape" in info:
            info["input_shape"] = tuple(info["input_shape"])

        # --- inputs: one source per frame -------------------------------
        # Each source is "random", a .npz/.bin path (all model inputs for a
        # frame) or a .npy path (single-input models).
        info["inputs"] = [
            i if i == "random" else _resolve_path(i, config_dir)
            for i in _split_list(info.get("inputs", "random"))
        ]

        # --- reference outputs (optional) --------------------------------
        info["ref_outputs"] = _resolve_path(
            info.get("ref_outputs", os.path.join("data", "ref_outputs", name)), config_dir)

        # --- merge global + model-specific compile options -----------------
        # (model-specific keys override, they don't *replace*, the global
        # option set)
        info["compile_options"] = {**global_compile_opts, **info.get("compile_options", {})}

        validated_models[name] = info

    if not validated_models:
        print(f"[ERROR] No models left after validation/filtering, filter={model_filter}")
        sys.exit(1)

    config["models"] = validated_models
    return config


# ===========================================================================
# Input loading (random / .npy) -- shared by compile() and infer()
# ===========================================================================

_DTYPE_RANGES = {
    np.int8: (-(2**7), 2**7 - 1), np.uint8: (0, 2**8 - 1),
    np.int16: (-(2**15), 2**15 - 1), np.uint16: (0, 2**16 - 1),
    np.int32: (-(2**31), 2**31 - 1), np.uint32: (0, 2**32 - 1),
    np.int64: (-(2**63), 2**63 - 1), np.uint64: (0, 2**63),
}


def _load_random(shape, dtype, seed=0):
    if any(not isinstance(d, (int, np.integer)) for d in shape):
        raise ValueError(f"[ERROR] Random loader does not support dynamic shape {shape}")
    np.random.seed(seed)
    if dtype == np.bool_:
        return np.random.binomial(1, 0.5, size=shape).astype(dtype)
    if dtype in _DTYPE_RANGES:
        low, high = _DTYPE_RANGES[dtype]
        return np.random.randint(low, high + 1, size=shape).astype(dtype)
    return np.random.randn(*shape).astype(dtype)


def load_input_frame(source: str, input_details: list, frame_idx: int = 0) -> list:
    """
    Build one frame of model inputs: a list of ndarrays ordered like `input_details`.

    `source` is "random", a .npz path, a .bin path, or (single-input models
    only) a .npy path.

    A .npz holds one array per model input. Arrays are matched to inputs by
    name when the keys are input names, else by file order. Each array is
    either one frame (same element count as the input) or stacked frames of
    shape (N, *input_shape), in which case `frame_idx` selects the row (row 0
    is reused once the frames run out).

    A .bin holds all inputs concatenated as raw bytes in each input's dtype.
    """
    if source == "random":
        return [_load_random(d["shape"], d["dtype"]) for d in input_details]

    if not os.path.isfile(source):
        raise FileNotFoundError(f"[ERROR] {source} not found")

    if source.endswith(".bin"):
        raw = np.fromfile(source, dtype=np.uint8)
        offset, frame = 0, []
        for d in input_details:
            dtype = np.dtype(d["dtype"])
            nbytes = math.prod(d["shape"]) * dtype.itemsize
            if offset + nbytes > len(raw):
                raise ValueError(f"[ERROR] {source}: not enough data for input '{d['name']}' "
                                 f"(need {nbytes} bytes at offset {offset}, "
                                 f"file has {len(raw)} bytes)")
            frame.append(raw[offset:offset + nbytes].view(dtype).reshape(d["shape"]).copy())
            offset += nbytes
        return frame

    if source.endswith(".npy"):
        if len(input_details) != 1:
            raise ValueError(f"[ERROR] {source}: a .npy holds one array but the model has "
                             f"{len(input_details)} inputs; use a .npz")
        arrays = [np.load(source)]
    elif source.endswith(".npz"):
        data = np.load(source)
        names = [d["name"] for d in input_details]
        arrays = [data[n] for n in names] if set(names) <= set(data.files) else list(data.values())
        if len(arrays) != len(input_details):
            raise ValueError(f"[ERROR] {source} has {len(arrays)} arrays but the model "
                             f"expects {len(input_details)} inputs")
    else:
        raise ValueError(f"[ERROR] Unsupported input source '{source}' "
                         f"(expected 'random', a .npz, .npy or .bin path)")

    frame = []
    for d, arr in zip(input_details, arrays):
        shape = tuple(d["shape"])
        volume = math.prod(shape)
        if arr.shape == shape:
            frame.append(arr.astype(d["dtype"]))
        elif arr.ndim == len(shape) + 1 and math.prod(arr.shape[1:]) == volume:
            idx = frame_idx if frame_idx < arr.shape[0] else 0
            frame.append(arr[idx].reshape(shape).astype(d["dtype"]))
        elif arr.size == volume:
            frame.append(arr.reshape(shape).astype(d["dtype"]))
        else:
            raise ValueError(f"[ERROR] {source}: array shape {arr.shape} is not compatible with "
                             f"input '{d['name']}' of shape {shape}")
    return frame


def apply_input_override(input_details: list, info: dict) -> list:
    """Apply the optional per-model `input_name`/`input_shape` override and make
    sure every input shape is static."""
    details = [dict(d) for d in input_details]
    if "input_shape" in info:
        match = [d for d in details if d["name"] == info["input_name"]]
        if not match:
            raise ValueError(f"[ERROR] input_name '{info['input_name']}' is not a model input "
                             f"(inputs: {[d['name'] for d in details]})")
        match[0]["shape"] = list(info["input_shape"])
    for d in details:
        if any(not isinstance(x, (int, np.integer)) for x in d["shape"]):
            raise ValueError(f"[ERROR] Input '{d['name']}' has dynamic shape {d['shape']}; "
                             f"set 'input_name' and 'input_shape' for this model in the config")
    return details


def infer_onnx_shapes(model_path: str, output_path: str) -> str:
    """Run ONNX shape inference on `model_path`, writing the result to
    `output_path` (the source model is left untouched). Returns the path to
    compile from; falls back to `model_path` if inference fails."""
    import onnx

    try:
        onnx.shape_inference.infer_shapes_path(model_path, output_path)
        return output_path
    except Exception as e:
        print(f"[WARN] ONNX shape inference failed ({e}); compiling the original model")
        return model_path


def compare_outputs(model_name: str, outputs: dict, ref_dir: str) -> None:
    """Compare `outputs` ({output_name: ndarray}, frame 0) with reference
    outputs at `<ref_dir>/<model_name>_<output_name>.bin` (float32) and print
    NMSE and absolute-difference statistics. Missing references are skipped."""
    for out_name, arr in outputs.items():
        ref_path = os.path.join(ref_dir, f"{model_name}_{out_name}.bin".replace("/", "_"))
        if not os.path.isfile(ref_path):
            print(f"[WARN] [{model_name}] No reference for output '{out_name}'; "
                  f"place it at {ref_path} to enable comparison")
            continue
        ref = np.fromfile(ref_path, dtype=np.float32).astype(np.float64)
        cur = np.asarray(arr, dtype=np.float32).astype(np.float64).ravel()
        if ref.shape != cur.shape:
            print(f"[WARN] [{model_name}] '{out_name}': reference has {ref.size} elements, "
                  f"output has {cur.size}; skipping comparison")
            continue
        mse = np.mean((ref - cur) ** 2)
        power = np.mean(ref ** 2)
        nmse = (0.0 if mse == 0 else float("inf")) if power == 0 else mse / power
        diff = np.abs(ref - cur)
        print(f"[INFO] [{model_name}] '{out_name}' vs reference: NMSE={nmse:.6e} "
              f"max|diff|={diff.max():.6e} mean|diff|={diff.mean():.6e}")


# ===========================================================================
# ONNX model introspection
# ===========================================================================

_ONNX_TO_NP = {
    1: np.float32, 2: np.uint8, 3: np.int8, 4: np.uint16, 5: np.int16,
    6: np.int32, 7: np.int64, 9: np.bool_, 11: np.double, 12: np.uint32, 13: np.uint64,
}


# Optional, not "X | None": this file also runs on the board, where the arm64
# wheel allows Python 3.9.
def get_model_io(model_path: str, save_details: bool = False,
                 model_name: Optional[str] = None,  # noqa: UP045
                 output_base: Optional[str] = None):  # noqa: UP045
    """Return (input_details, output_details); each entry is {'name','shape','dtype'}.

    If ``save_details`` is True, the function saves the returned details to a JSON file
    as ``model_io.json`` directly under ``output_base`` (or ``output_base/model_name``
    if ``model_name`` is also provided). When ``save_details`` is False and
    ``output_base`` is provided, the function will attempt to load the cached details
    from that location before recomputing them via ONNX.
    """

    import json

    # Resolve cache path if we have enough context
    cache_path = None
    if output_base:
        cache_dir = os.path.join(output_base, model_name) if model_name else output_base
        cache_path = os.path.join(cache_dir, "model_io.json")
        # If we are not asked to save, try loading cached details first
        if not save_details:
            if not os.path.isfile(cache_path):
                print(f"[WARN] model_io.json not found at {cache_path}.")
                print("[WARN] This file is normally generated during compilation and contains "
                      "the model's")
                print("[WARN] input/output tensor names, shapes, and dtypes in the following "
                      "format:\n")
                print('   { "input_details":  [{"name": ..., "shape": [...], "dtype": ...}, ...],')
                print('      "output_details": [{"name": ..., "shape": [...], '
                      '"dtype": ...}, ...] }\n')
                print("[WARN] Falling back to reading model I/O details directly from the "
                      "ONNX file.")
                print("[WARN] This requires the 'onnx' package to be installed on this device.\n")
            else:
                try:
                    with open(cache_path) as f:
                        cached = json.load(f)

                    input_details = cached.get("input_details", [])
                    output_details = cached.get("output_details", [])

                    # Validate all entries have the required non-null fields
                    required_keys = ("name", "shape", "dtype")
                    for section, entries in (("input_details", input_details),
                                              ("output_details", output_details)):
                        if not entries:
                            raise ValueError(f"'{section}' is empty or missing")
                        for entry in entries:
                            missing = [k for k in required_keys if not entry.get(k)]
                            if missing:
                                raise ValueError(
                                    f"Entry in '{section}' is missing or has null fields: "
                                    f"{missing} — entry: {entry}")

                    # Convert dtype strings back to numpy dtypes
                    for d in input_details:
                        d["dtype"] = np.dtype(d["dtype"])
                    for d in output_details:
                        d["dtype"] = np.dtype(d["dtype"])

                    return input_details, output_details
                except Exception as e:
                    print(f"[WARN] Failed to use cached model I/O from {cache_path}: {e}")
                    print("[WARN] Falling back to reading model I/O details directly from the "
                          "ONNX file.")
                    print("[WARN] This requires the 'onnx' package to be installed on this "
                          "device.\n")

    # Load model and compute details
    import onnx
    model = onnx.load(model_path)
    initializer_names = {i.name for i in model.graph.initializer}

    def tensor_info(v):
        t = v.type.tensor_type
        shape = [d.dim_value if d.dim_param == "" else d.dim_param for d in t.shape.dim]
        return {"name": v.name, "shape": shape, "dtype": _ONNX_TO_NP.get(t.elem_type, np.float32)}

    input_details = [tensor_info(v) for v in model.graph.input if v.name not in initializer_names]
    output_details = [tensor_info(v) for v in model.graph.output]

    # Save cache if requested (serialize numpy dtypes as strings)
    if save_details and output_base:
        cache_dir = os.path.join(output_base, model_name) if model_name else output_base
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, "model_io.json")
        # Convert dtype objects to their string names for JSON serialization
        serial_input = [{**d, "dtype": np.dtype(d["dtype"]).name} for d in input_details]
        serial_output = [{**d, "dtype": np.dtype(d["dtype"]).name} for d in output_details]
        with open(cache_path, "w") as f:
            json.dump({"input_details": serial_input, "output_details": serial_output}, f, indent=2)

    return input_details, output_details


def save_model_io(model_path, input_details, artifacts_dir):
    """Write model_io.json with the compiled input shapes and the ONNX outputs."""
    import json

    _, output_details = get_model_io(model_path)
    ser = lambda ds: [{**d, "dtype": np.dtype(d["dtype"]).name} for d in ds]  # noqa: E731
    with open(os.path.join(artifacts_dir, "model_io.json"), "w") as f:
        json.dump({"input_details": ser(input_details), "output_details": ser(output_details)},
                  f, indent=2)
