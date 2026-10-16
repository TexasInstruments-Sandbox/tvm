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
"""Compile a model (ONNX or Relax) into a TI C7x DSP artifact.

Single entry point::

    from tvm.contrib.c7x.compile import compile_model

    ok = compile_model(
        platform="j722s",
        compile_for_device=["evm"],
        compile_options={},
        artifacts_dir="artifacts/resnet18",
        model_path="resnet18.onnx",
        input_shape_dict={"input.1": [1, 3, 224, 224]},
    )
    # ok is True; the artifact is artifacts/resnet18/lib0.out.c7x_dload

``relax.build`` is invoked exactly once (``build_c_sources``).  TIDL offload,
when enabled, is a pre-step (partition + import + calibrate, Relax -> Relax)
and a post-step (extra bridge C sources handed to the native build).

Limitations
-----------
* Both devices (``pc`` and ``evm``) build from the installed wheel.
* Requires an x86 host with the TI C7000 compiler (``TI_CGT_C7000_PATH``) and
  ``cmake``.  ``tidl`` in ``compile_options`` uses the TIDL tools directory
  packaged in ``tvm`` (or ``compile_options["tidl_tools_path"]``); no
  environment variable is read.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

# ---------------------------------------------------------------------------
# Minimal colour helpers (stdlib only, no logging library).
# The four main section headings are coloured green, and build failures are
# coloured red; every other message is printed in the default terminal colour.
# Colours are disabled when stdout is not a TTY or when NO_COLOR is set
# (https://no-color.org/).
# ---------------------------------------------------------------------------

_GREEN = "\033[1;32m"
_RED = "\033[1;31m"
_RESET = "\033[0m"


def _supports_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    try:
        return sys.stdout.isatty()
    except Exception:
        return False

def _colorize(text: str, color: str = _GREEN) -> str:
    return f"{color}{text}{_RESET}" if _supports_color() else text


def log_heading(msg: str, *args) -> None:
    """Print a main section heading in green."""
    print(_colorize(msg % args if args else msg))


def log(msg: str, *args) -> None:
    """Print a message in the default terminal colour."""
    print(msg % args if args else msg)


def log_error(msg: str, *args) -> None:
    """Print a failure message in red."""
    print(_colorize(msg % args if args else msg, _RED))


VALID_TARGETS = ("c7x_host", "c7x_dload")

# ``compile_for_device`` names -> the internal build target each one selects.
DEVICE_TARGETS = {"pc": "c7x_host", "evm": "c7x_dload"}


def _parse_compile_for_device(compile_for_device) -> List[str]:
    """Map ``compile_for_device`` to the internal targets to build, in order.

    Accepts a list of device names (``["pc", "evm"]``) or a comma-separated
    string (``"pc,evm"``).  Duplicates are dropped.  Raises ``ValueError`` for
    an empty value or an unknown device name.
    """
    if isinstance(compile_for_device, str):
        names = [n.strip() for n in compile_for_device.split(",")]
    else:
        names = [str(n).strip() for n in (compile_for_device or [])]
    if not names or not all(names):
        raise ValueError(
            f"compile_for_device must name at least one of {sorted(DEVICE_TARGETS)}; "
            f"got {compile_for_device!r}"
        )
    unknown = [n for n in names if n not in DEVICE_TARGETS]
    if unknown:
        raise ValueError(
            f"Unknown compile_for_device {unknown!r}; expected a list or comma-separated "
            f"string of {sorted(DEVICE_TARGETS)}"
        )
    return list(dict.fromkeys(DEVICE_TARGETS[n] for n in names))


def _device_names(targets: Sequence[str]) -> List[str]:
    """Inverse of :func:`_parse_compile_for_device`: internal targets -> device names."""
    by_target = {t: d for d, t in DEVICE_TARGETS.items()}
    return [by_target[t] for t in targets]

# Boards ``platform`` accepts.
BOARDS = ("j722s", "beagley-ai", "am62d")

_ARTIFACT_NAMES = {
    "c7x_host": "cg_dsp.c7x_host",
    "c7x_dload": "lib0.out.c7x_dload",
}

# ``compile_options`` keys that select how the model is built, with the default
# used when ``compile_options`` leaves them out.  Every other key is a TIDL
# import option.  ``platform`` is a keyword argument, not a ``compile_options`` key.
_COMPILE_OPTION_DEFAULTS = {
    "tidl": False,
    "mmalib": False,
    "tidl_kernels": False,
    "profile_layers": False,
}
CALIBRATION_FRAMES_KEY = "advanced_options:calibration_frames"


# ===========================================================================
# Board / target helpers
# ===========================================================================


def _check_board(board) -> str:
    """Return ``board`` if it is one of :data:`BOARDS`, else raise ``ValueError``."""
    if board not in BOARDS:
        raise ValueError(f"Unknown board {board!r}; expected one of {list(BOARDS)}")
    return board


def make_target_string(
    target: str,
    board: str,
    *,
    mmalib: bool = True,
    use_cpp_api: bool = True,
    profile_layers: bool = False,
    tidl_runtime: bool = False,
    tidl_kernels: Optional[bool] = None,
) -> str:
    """Build the ``c_static_lib`` target string for ``target`` on ``board``.

    Port of ``dsp_utils.get_target_string`` with the board passed explicitly.
    ``tidl_kernels`` (``c7x_dload`` only) says whether the firmware exports
    TIDL's standalone kernels; ``None`` uses the board default (off on
    ``beagley-ai`` only).
    """
    if target not in VALID_TARGETS:
        raise ValueError(f"Unknown target {target!r}; expected one of {VALID_TARGETS}")

    s = "c_static_lib -mcpu=c7x"
    if profile_layers:
        s += " -profile-layers"
    if use_cpp_api:
        s += " -use-cpp-api=1"
    if tidl_kernels is None:
        tidl_kernels = board != "beagley-ai"
    if target == "c7x_dload" and not tidl_kernels:
        s += " -tidl-kernels=0"
    if board == "am62d":
        # 240 KB of L2 scratch rather than the 1.25 MB target default.
        s += " -l2-sram-size=245760"
    if mmalib:
        s += " -mmalib=1"
    if tidl_runtime:
        s += " -tidl-runtime=1"
    return s


def check_environment() -> None:
    """Raise ``EnvironmentError`` if the native toolchain is not usable."""
    if not os.environ.get("TI_CGT_C7000_PATH"):
        raise EnvironmentError("TI_CGT_C7000_PATH is not set (path to the TI C7000 compiler).")
    if shutil.which("cmake") is None:
        raise EnvironmentError("cmake not found on PATH.")
    log(
        f"\nUsing C7x compiler: TI_CGT_C7000_PATH={os.environ.get('TI_CGT_C7000_PATH')}\n"
        f"Cmake directory: cmake={shutil.which('cmake')}"
    )

# ===========================================================================
# Step: Relax -> generated C sources (the only relax.build call)
# ===========================================================================


def build_c_sources(
    mod,
    target_string: str,
    output_dir: Union[str, Path],
    relax_pipeline=None,
) -> Path:
    """``relax.build`` ``mod`` for ``target_string`` and write the C sources.

    Writes ``lib*.c``, ``weights.bin`` and (for static entry shapes)
    ``tvm_dsp_io_meta.bin`` into ``output_dir``.  Port of
    ``dsp_utils.compile_for_dsp``.
    """
    import tvm
    from tvm import relax
    from tvm.contrib.c7x.io_meta import write_io_meta
    from tvm.support import tar

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log("Compiling for DSP with target: %s", target_string)

    tvm_target = tvm.target.Target(target_string)
    if relax_pipeline is None:
        from tvm.relax.backend.cpu_generic.pipeline import get_default_pipeline

        relax_pipeline = get_default_pipeline(tvm_target)

    with tvm_target:
        with tvm.transform.PassContext(opt_level=3):
            executable = relax.build(
                mod,
                tvm_target,
                exec_mode="compiled",
                system_lib=True,
                relax_pipeline=relax_pipeline,
                tir_pipeline=None,  # target-aware TIR pipeline
            )

    tar_path = output_dir / "model_library.tar"
    executable.export_library(str(tar_path), target=tvm_target)
    tar.untar(str(tar_path), str(output_dir))
    log("Generated code at %s", output_dir)

    if not sorted(output_dir.glob("lib*.c")):
        raise FileNotFoundError(f"No generated code (lib*.c) found in {output_dir}")
    if not (output_dir / "weights.bin").exists():
        raise FileNotFoundError(f"Weights file not found: {output_dir / 'weights.bin'}")

    # Declared input/output sizes for per-buffer dmabuf sizing. Remove any
    # stale blob so a previous compile's capacities are never embedded.
    io_meta_path = output_dir / "tvm_dsp_io_meta.bin"
    if not write_io_meta(mod, io_meta_path):
        io_meta_path.unlink(missing_ok=True)
        log("No tvm_dsp_io_meta.bin written (model has no declared IO).")
    else:
        log("Wrote tvm_dsp_io_meta.bin: %s", io_meta_path)

    return output_dir


# ===========================================================================
# Step: generated C sources -> native artifact
# ===========================================================================


def _tvm_home() -> Optional[Path]:
    """TVM source root, or None when running from an installed wheel."""
    env = os.environ.get("TVM_HOME")
    if env:
        return Path(env)
    # python/tvm/contrib/c7x/compile.py -> repo root is parents[4] in a source
    # checkout; inside site-packages it is not a source tree.
    guess = Path(__file__).resolve().parents[4]
    return guess if (guess / "src" / "runtime" / "ti_dsp").is_dir() else None


def _run_cmake(cmake_cmd: List[str], build_dir: Path, build_args: List[str]) -> None:
    log_path = build_dir / "cmake.log"
    with open(log_path, "w") as f:
        rc = subprocess.run(
            cmake_cmd, cwd=str(build_dir), stdout=f, stderr=subprocess.STDOUT, check=False
        ).returncode
        if rc != 0:
            raise RuntimeError(f"CMake configuration failed (rc={rc}). Check {log_path}")
        rc = subprocess.run(
            ["cmake", "--build", ".", *build_args],
            cwd=str(build_dir),
            stdout=f,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode
        if rc != 0:
            raise RuntimeError(f"Build failed (rc={rc}). Check {log_path}")


def build_dynmod(
    generated_dir: Path,
    build_dir: Path,
    weights_file: Optional[Path] = None,
    io_meta_file: Optional[Path] = None,
    tidl_bridge: Optional[str] = None,
    use_tidl: bool = False,
    tidl_artifacts_dir: Optional[str] = None,
    build_type: str = "Release",
    fp_reassoc_off: bool = False,
    board: Optional[str] = None,
) -> Path:
    """Build a C7x DLOAD relocatable module (``lib0.out``) from generated code.

    Uses ``src/runtime/ti_dsp/dynmod`` (bundled with the wheel, else the source
    tree) and the TI C7x cross-compiler toolchain; ``board="am62d"`` selects the
    AM62D toolchain, anything else the J722S one.
    """
    # The toolchain takes the SoC device, not the board name (j722s and
    # beagley-ai both build for the j722s device).
    device = "am62d" if board == "am62d" else "j722s"
    tvm_home = _tvm_home()
    try:
        from tvm.data.ti_dsp.paths import find_dsp_runtime_dir

        dsp_runtime_dir = find_dsp_runtime_dir()
    except ImportError:
        dsp_runtime_dir = None
    if dsp_runtime_dir is None:
        if tvm_home is None:
            raise FileNotFoundError(
                "DSP runtime directory not found: not bundled in the installed "
                "package and TVM_HOME is not set."
            )
        dsp_runtime_dir = tvm_home / "src" / "runtime" / "ti_dsp"

    dynmod_cmake = dsp_runtime_dir / "dynmod"
    toolchain_name = "toolchain-c7x.cmake"
    toolchain_file = dsp_runtime_dir / "cmake" / toolchain_name
    if not toolchain_file.exists():
        raise FileNotFoundError(f"Toolchain file not found: {toolchain_file}")
    if not dynmod_cmake.exists():
        raise FileNotFoundError(f"Dynmod CMakeLists.txt not found: {dynmod_cmake}")

    generated_dir = Path(generated_dir).resolve()
    build_dir = Path(build_dir).resolve()
    build_dir.mkdir(parents=True, exist_ok=True)

    # DSP_RUNTIME_DIR is the anchor for every path the build needs; TVM_HOME is
    # only passed when there is a source tree (the cmake env override is a
    # fallback for headers the runtime dir does not carry).
    cmake_cmd = [
        "cmake",
        *([f"-DTVM_HOME={tvm_home}"] if tvm_home is not None else []),
        f"-DDSP_RUNTIME_DIR={dsp_runtime_dir}",
        f"-DCMAKE_BUILD_TYPE={build_type}",
        f"-DCMAKE_TOOLCHAIN_FILE={toolchain_file}",
        f"-DGENERATED_CODE_DIR={generated_dir}",
        f"-DTVM_DSP_DEVICE={device}",
    ]
    if weights_file is not None and Path(weights_file).exists():
        cmake_cmd.append(f"-DWEIGHTS_FILE={Path(weights_file).resolve()}")
    if io_meta_file is not None and Path(io_meta_file).exists():
        cmake_cmd.append(f"-DIO_META_FILE={Path(io_meta_file).resolve()}")
    if tidl_bridge:
        cmake_cmd.append(f"-DTIDL_BRIDGE_SOURCES={tidl_bridge}")
    if use_tidl:
        cmake_cmd.append("-DUSE_TIDL=ON")
    if tidl_artifacts_dir:
        cmake_cmd.append(f"-DTIDL_ARTIFACTS_DIR={tidl_artifacts_dir}")
    if fp_reassoc_off:
        cmake_cmd.append("-DFP_REASSOC_OFF=ON")
    cmake_cmd.append(str(dynmod_cmake))

    log("Building C7x DLOAD module: %s", generated_dir)
    _run_cmake(cmake_cmd, build_dir, [])

    module = build_dir / "lib0.out"
    if not module.exists():
        raise FileNotFoundError(f"Module not found after build: {module}")
    log("C7x DLOAD module built: %s", module)
    return module


def build_c7x_host(
    generated_dir: Path,
    build_dir: Path,
    tidl_bridge=None,
    use_tidl: bool = False,
    tidl_artifacts_dir: Optional[str] = None,
    build_type: str = "Release",
    board: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Path:
    """Build a C7x host-emulation executable (``cg_dsp``) from generated code.

    Uses the harness bundled with the wheel (``tvm/data/ti_dsp/host``), else the
    ``dsp-cpp`` project under ``$TVM_HOME/tests/ti-dsp-runtime``.  TIDL links the
    libraries in the TIDL tools directory's ``host/`` (``config["tidl_tools_dir"]``,
    see ``tvm.relax.backend.tidl.tools``).
    """
    tvm_home = _tvm_home()
    dsp_cpp_dir = None
    dsp_runtime_dir = None
    try:
        from tvm.data.ti_dsp.paths import find_dsp_runtime_dir, find_host_harness_dir

        dsp_cpp_dir = find_host_harness_dir()
        dsp_runtime_dir = find_dsp_runtime_dir() if dsp_cpp_dir is not None else None
    except ImportError:
        pass
    if dsp_cpp_dir is None and tvm_home is not None:
        dsp_cpp_dir = tvm_home / "tests" / "ti-dsp-runtime" / "dsp-cpp"
        dsp_runtime_dir = tvm_home / "src" / "runtime" / "ti_dsp"
    if dsp_cpp_dir is None or not dsp_cpp_dir.exists():
        raise FileNotFoundError(
            f"dsp-cpp project not found: {dsp_cpp_dir}. It is not bundled in the "
            "installed package; set TVM_HOME to the TVM source root."
        )

    generated_dir = Path(generated_dir).resolve()
    build_dir = Path(build_dir).resolve()
    build_dir.mkdir(parents=True, exist_ok=True)

    cmake_cmd = [
        "cmake",
        "-DTVM_DSP_TARGET=c7x_host",
        # The harness finds the runtime headers and libraries through
        # DSP_RUNTIME_DIR (bundled data dir, or the source tree's ti_dsp).
        f"-DDSP_RUNTIME_DIR={dsp_runtime_dir}",
        *([f"-DTVM_HOME={tvm_home}"] if tvm_home is not None else []),
        f"-DCMAKE_BUILD_TYPE={build_type}",
        f"-DGENERATED_CODE_DIR={generated_dir}",
        f"-DWEIGHTS_FILE={generated_dir / 'weights.bin'}",
    ]
    if tidl_bridge is not None:
        if isinstance(tidl_bridge, (list, tuple)):
            cmake_cmd.append("-DTIDL_BRIDGE_SOURCES=" + ";".join(str(p) for p in tidl_bridge))
        else:
            cmake_cmd.append(f"-DTIDL_BRIDGE_SOURCES={tidl_bridge}")
    if use_tidl:
        from tvm.relax.backend.tidl import tools as tidl_tools

        cmake_cmd.append("-DUSE_TIDL=ON")
        cmake_cmd.append(f"-DTIDL_HOST_LIB_DIR={tidl_tools.host_lib_dir(config)}")
    if tidl_artifacts_dir:
        cmake_cmd.append(f"-DTIDL_ARTIFACTS_DIR={tidl_artifacts_dir}")
    if board == "am62d":
        cmake_cmd.append("-DTVM_BOARD=am62d")
    cmake_cmd.append(str(dsp_cpp_dir))

    log("Building C7x host emulation executable: %s", generated_dir)
    _run_cmake(cmake_cmd, build_dir, ["--parallel"])

    executable = build_dir / "cg_dsp"
    if not executable.exists():
        raise FileNotFoundError(f"Executable not found after build: {executable}")
    log("C7x Host emulation executable built: %s", executable)
    return executable


def _copy_artifact(src: Path, dest: Path) -> None:
    shutil.copyfile(src, dest)
    if os.access(src, os.X_OK):
        os.chmod(dest, os.stat(dest).st_mode | 0o111)


# ===========================================================================
# Public entry point
# ===========================================================================


def _find_firmware_manifest(board: str, firmware_manifest) -> Optional[Path]:
    """The manifest of the firmware ``c7x_dload`` code will run on, or None."""
    if firmware_manifest is not None:
        path = Path(firmware_manifest)
        if path.is_dir():
            path = path / "manifest.json"
        if not path.is_file():
            raise FileNotFoundError(f"firmware_manifest: {path} does not exist")
        return path

    from tvm.data.ti_dsp.paths import FIRMWARE_MANIFEST_ENV, find_firmware_manifests

    found = find_firmware_manifests(board)
    if len(found) > 1:
        # Several firmware builds for this board in a source tree (e.g. with
        # and without TIDL). Assume the newest is the one deployed.
        found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        log_error(
            "WARNING: several firmware builds for %s: %s\n  checking against the newest, "
            "%s; if that is not the one on the board, set %s or firmware_manifest=.",
            board, [str(p.parent.name) for p in found], found[0], FIRMWARE_MANIFEST_ENV,
        )
    return found[0] if found else None


def _check_firmware_manifest(manifest: dict, path: Path, board, *, tidl, mmalib, tidl_kernels):
    """Warn when the options that are on need firmware the manifest says it lacks.

    Mismatches are warnings, not errors: the manifest found may not be the
    firmware actually deployed (e.g. several builds for one board in a source
    tree), so the options are kept as given.
    """
    fw_board = manifest.get("board")
    fw = {k: manifest.get(k) for k in ("tidl", "tidl_kernels", "mmalib")}
    problems = []
    if fw_board != board:
        problems.append(f"it was built for board {fw_board!r}, not {board!r}")
    if tidl and fw["tidl"] is False:
        problems.append("tidl=True, but it was built with --tidl OFF")
    if mmalib and fw["mmalib"] is False:
        problems.append("mmalib=True, but it was built with --mmalib OFF")
    if tidl_kernels and fw["tidl_kernels"] is False:
        problems.append("tidl_kernels=True, but it was built without TIDL's standalone kernels")
    for problem in problems:
        log_error("WARNING: c7x_dload: firmware %s: %s.", path, problem)
    if problems:
        log_error(
            "  The module may fail to load or crash the DSP on that firmware. Rebuild the "
            "firmware, change the options, or point firmware_manifest at the manifest of "
            "the firmware actually deployed."
        )


def _resolve_calibration_frames(frames, num_frames):
    """Pick ``num_frames`` calibration frames from ``frames``.

    One frame is repeated ``num_frames`` times; otherwise the first
    ``num_frames`` are used.  ``num_frames=None`` uses every frame.
    """
    if num_frames is None or not frames:
        return frames
    if not isinstance(num_frames, int) or isinstance(num_frames, bool) or num_frames < 1:
        raise ValueError(
            f"{CALIBRATION_FRAMES_KEY} must be a positive integer, got {num_frames!r}"
        )
    if len(frames) == 1:
        return list(frames) * num_frames
    if len(frames) < num_frames:
        raise ValueError(
            f"{CALIBRATION_FRAMES_KEY}={num_frames}, but only {len(frames)} "
            "calibration_input_list were given"
        )
    return list(frames[:num_frames])


def _runtime_input_names(mod) -> List[str]:
    """Names of ``main``'s runtime inputs (its weights are already bound)."""
    return [p.name for p in mod["main"].params]


def _calibration_frames_by_position(frames, input_names: Sequence[str]) -> list:
    """Turn ``{input_name: tensor}`` calibration frames into the TIDL backend's layout.

    The backend takes one array per frame for a single-input model, or a list of
    arrays in ``input_names`` order for several inputs.  Frames are matched to
    inputs by name, so a frame's key order does not matter.  A single dict is
    accepted as one frame.  Raises ``ValueError`` for a frame that is not a dict,
    a name that is not a model input, or an input a frame leaves out.
    """
    if isinstance(frames, Mapping):
        frames = [frames]
    ordered = []
    for i, frame in enumerate(frames):
        if not isinstance(frame, Mapping):
            raise ValueError(
                "calibration_input_list must hold one {input_name: array} dict per "
                f"frame; frame {i} is a {type(frame).__name__}"
            )
        for name in frame:
            if name not in input_names:
                raise ValueError(
                    f"Specified input name, {name}, is not found in the model "
                    f"(inputs: {list(input_names)})."
                )
        missing = [n for n in input_names if n not in frame]
        if missing:
            raise ValueError(f"calibration_input_list frame {i} is missing inputs {missing}.")
        # Accept tvm tensors as well as numpy arrays.
        arrays = [
            frame[n].numpy() if hasattr(frame[n], "numpy") else frame[n] for n in input_names
        ]
        ordered.append(arrays[0] if len(arrays) == 1 else arrays)
    return ordered


def compile_model(
    *,
    platform: str,
    compile_for_device: Union[str, Sequence[str]],
    compile_options: Mapping[str, Any],
    artifacts_dir: Union[str, Path],
    calibration_input_list: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]] = None,
    model_path: Optional[Union[str, Path]] = None,
    input_shape_dict: Optional[Dict[str, Sequence[int]]] = None,
    mod: Optional[Any] = None,
    params: Optional[Dict[Any, Any]] = None,
    firmware_manifest: Optional[Union[str, Path]] = None,
    keep_generated: bool = True,
) -> bool:
    """Compile an ONNX model or Relax module for the C7x DSP.

    Every argument is keyword-only.  The names and their order follow
    ``tvm.contrib.tidl.compile_model`` in neo-tvm where an argument does the
    same job.

    Parameters
    ----------
    platform : str
        The board: ``j722s``, ``beagley-ai`` or ``am62d``.
    compile_for_device : list of str | str
        ``"pc"`` (x86 host emulation, builds ``cg_dsp.c7x_host``)
        ``"evm"`` (the board, builds ``lib0.out.c7x_dload``)
        Boaht using: ``["pc", "evm"]`` / ``"pc,evm"``.
        With both, the TIDL import/calibration runs once and each device is
        built from it; A failure in one device is printed and does not stop
        the other, but the call then returns ``False``.
    compile_options : mapping
        A ``compile_options`` block as written in a config file; pass ``{}``
        for the defaults.  These keys select how the model is built:

        * ``tidl`` (bool, default off): offload eligible subgraphs to TIDL needs ``calibration_input_list``.
        * ``mmalib`` (bool): to include mmalib kernels in TVM code generation
        * ``tidl_kernels`` (bool): to include tidl-kernels in TVM code generation
        * ``profile_layers`` (bool, default off): build with ``-profile-layers``
        * ``tidl_tools_path`` (str): staged TIDL tools directory

        Every other key is a TIDL import option
    artifacts_dir : str | Path
        Path to place the compiled artifacts
    calibration_input_list : list of dict, optional
        A dictionary where the key is input name and the value is input tensor.
        Required when ``compile_options["tidl"]`` is true, ignored otherwise.
    model_path : str | Path, optional
        Path to an ``.onnx`` file.
    input_shape_dict : dict, optional
        ``{input_name: shape}`` giving a static shape for every runtime input of the ONNX model.  
        Required with ``model_path``
        Ignored with ``mod``.
    mod : tvm.IRModule, optional
        A Relax module instead of an ONNX file.  It needs a function named ``main``, 
        and every weight of ``main`` must end up bound as a constant,
        either already in the module or through ``params``; 
    params : dict, optional
        The parameter dict used by Relax IR 
    firmware_manifest : str | Path, optional
        Path to manifest.json consisting of the configuration the firware was built with
    keep_generated : bool
        Keep ``generated_<target>/`` (generated C sources) after the build.
    Returns
    -------
    bool
        ``True`` if every requested device was built, ``False`` if any failed.
        The failure is printed; the artifacts of devices that did build stay
        in ``artifacts_dir``.

    Raises
    ------
    ValueError, EnvironmentError
        On bad arguments or a missing toolchain, before anything is built.
    """
    targets = _parse_compile_for_device(compile_for_device)
    _check_model_arguments(model_path, mod, params)

    # Split compile_options into build settings and TIDL import options.
    opts = dict(compile_options)
    for key in ("platform", "board"):
        if key in opts:
            raise ValueError(
                f"'{key}' is not a compile_options key; pass it as the platform= argument"
            )
    # None means auto-detect (the copy packaged in tvm).
    tidl_tools_path = opts.pop("tidl_tools_path", None)
    resolved = {}
    for key, default in _COMPILE_OPTION_DEFAULTS.items():
        value = opts.pop(key, None)
        resolved[key] = default if value is None else value
    board = _check_board(platform)
    tidl = bool(resolved["tidl"])
    mmalib, tidl_kernels = resolved["mmalib"], resolved["tidl_kernels"]
    profile_layers = bool(resolved["profile_layers"])
    tidl_options = opts

    if tidl:
        if isinstance(calibration_input_list, Mapping):
            calibration_input_list = [calibration_input_list]
        calibration_input_list = _resolve_calibration_frames(
            calibration_input_list, tidl_options.get(CALIBRATION_FRAMES_KEY)
        )
        if not calibration_input_list:
            raise ValueError(
                "tidl requires calibration_input_list (a list of {input_name: array} dicts)."
            )

    # c7x_dload code runs on prebuilt firmware: check it can run the request.
    # c7x_host links its own runtime build, so there is nothing to check.
    manifest_path = None
    if "c7x_dload" in targets:
        manifest_path = _find_firmware_manifest(board, firmware_manifest)
        if manifest_path is None:
            log_error(
                "Warning: no firmware manifest found for board %s; not checking that "
                "the deployed firmware supports this configuration.", board,
            )
        else:
            import json

            _check_firmware_manifest(
                json.loads(manifest_path.read_text()), manifest_path, board,
                tidl=tidl, mmalib=mmalib, tidl_kernels=tidl_kernels,
            )

    artifacts_dir = Path(artifacts_dir).resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    # Clear build artifacts from a previous run so stale outputs never linger.
    # Top-level files (e.g. model_shaped.onnx created by the caller) are kept.
    for child in artifacts_dir.iterdir():
        if child.name.startswith("generated_") or child.name.startswith("build_"):
            shutil.rmtree(child, ignore_errors=True)
        elif child.name == "tidl_artifacts":
            shutil.rmtree(child, ignore_errors=True)
        elif child.is_file() and child.name in _ARTIFACT_NAMES.values():
            child.unlink(missing_ok=True)
    tidl_artifacts_dir = artifacts_dir / "tidl_artifacts"

    log_heading("\nStarting TVM model compiling for C7x: \n")

    log(
        f"  device:    {', '.join(_device_names(targets))}\n"
        f"  board:     {board}\n"
        f"  artifacts: {artifacts_dir}\n"
        f"  tidl:      {tidl}\n"
        f"  mmalib:    {mmalib}\n"
        f"  firmware:  {manifest_path or '(no manifest)'}\n"
        f"  profile:   {profile_layers}"
    )

    check_environment()

    mod = _load_module(model_path, input_shape_dict, mod, params)
    if tidl:
        calibration_input_list = _calibration_frames_by_position(
            calibration_input_list, _runtime_input_names(mod)
        )

    # --- TIDL pre-step: partition + import + calibrate (Relax -> Relax), once ---
    compiler = None
    artifacts: Dict = {}
    config: Dict[str, Any] = {}
    if tidl:
        from tvm.relax.backend.tidl import TIDLOffloadCompiler

        config = {
            "artifacts_dir": str(tidl_artifacts_dir),
            "num_calibration_frames": len(calibration_input_list),
            "calibration_inputs": list(calibration_input_list),
            "board": board,
        }
        if tidl_tools_path:
            config["tidl_tools_dir"] = str(tidl_tools_path)
        if tidl_options:
            config["tidl_options"] = dict(tidl_options)
        if profile_layers:
            config["profile_layers"] = True
        compiler = TIDLOffloadCompiler(config=config)
        log_heading("\nRunning TIDL Import and Calibration: (frames=%d, board=%s)\n",
                    len(calibration_input_list), board)
        mod, artifacts = compiler.compile(mod)
        log_heading("TIDL subgraphs detected: %d", len(artifacts))

    built: List[str] = []
    failed: List[str] = []
    for tgt in targets:
        if built:
            print()
        try:
            _build_target(
                tgt, mod, board, artifacts_dir, compiler, artifacts, tidl_artifacts_dir,
                config=config, mmalib=mmalib, tidl_kernels=tidl_kernels,
                profile_layers=profile_layers, keep_generated=keep_generated,
            )
            built.append(tgt)
        except Exception as e:  # one target failing must not hide the other
            log_error("Build failed for %s: %s: %s", tgt, type(e).__name__, e)
            failed.append(tgt)

    finish = log_error if failed else log
    finish(
        "\nCompilation finished: built=%s failed=%s \n",
        _device_names(built), _device_names(failed),
    )
    return not failed


def _build_target(
    tgt, mod, board, artifacts_dir, compiler, artifacts, tidl_artifacts_dir,
    *, config, mmalib, tidl_kernels, profile_layers, keep_generated,
) -> None:
    """relax.build (the only one) + optional TIDL bridge + native build for one target."""
    generated_dir = artifacts_dir / f"generated_{tgt}"
    build_dir = artifacts_dir / f"build_{tgt}"

    if tgt == "c7x_host":
        log_heading("\nBuilding for C7x Host emulation (c7x_host)")
    else:
        log_heading("\nBuilding for C7x deployment (c7x_dload)")

    # Plain builds use the C++ API on both targets; the TIDL flow has always
    # used it for c7x_dload only.
    use_cpp_api = (tgt == "c7x_dload") if compiler is not None else True
    target_string = make_target_string(
        tgt, board, mmalib=mmalib, use_cpp_api=use_cpp_api,
        profile_layers=profile_layers, tidl_runtime=bool(artifacts),
        tidl_kernels=tidl_kernels,
    )
    gen_dir = build_c_sources(mod, target_string, generated_dir)

    # --- TIDL post-step: bridge sources for the native build ---
    tidl_bridge = None
    if compiler is not None:
        from tvm.relax.backend.tidl import TIDLOffloadCompiler, generate_artifacts_c

        bridge_path = gen_dir / "tidl_bridge.c"
        TIDLOffloadCompiler.generate_bridge(
            mod, str(bridge_path), stub=False, artifacts_dir=str(tidl_artifacts_dir)
        )
        tidl_bridge = str(bridge_path)
        if tgt == "c7x_host":
            tidl_bridge = [tidl_bridge]
            if artifacts:
                artifacts_c = str(gen_dir / "tidl_artifacts.c")
                generate_artifacts_c(str(tidl_artifacts_dir), artifacts_c)
                tidl_bridge.append(artifacts_c)

    use_tidl = bool(artifacts)
    if tgt == "c7x_host":
        built = build_c7x_host(
            gen_dir, build_dir, tidl_bridge=tidl_bridge, use_tidl=use_tidl, board=board,
            config=config,
        )
    else:
        weights = gen_dir / "weights.bin"
        io_meta = gen_dir / "tvm_dsp_io_meta.bin"
        built = build_dynmod(
            gen_dir,
            build_dir,
            weights_file=weights if weights.exists() else None,
            io_meta_file=io_meta if io_meta.exists() else None,
            tidl_bridge=tidl_bridge,
            use_tidl=use_tidl,
            tidl_artifacts_dir=str(tidl_artifacts_dir) if use_tidl else None,
            board=board,
        )

    dest = artifacts_dir / _ARTIFACT_NAMES[tgt]
    _copy_artifact(built, dest)
    if not keep_generated:
        shutil.rmtree(gen_dir, ignore_errors=True)


def _check_input_shapes(model, input_shape_dict) -> Dict[str, List[int]]:
    """Return ``input_shape_dict`` with list shapes, after checking it names every model input.

    ``from_onnx`` accepts an empty or partial dict and silently ignores names
    that are not inputs, so a typo would go unnoticed.  The runtime inputs are
    the graph inputs that are not initializers (older ONNX exports list weights
    as graph inputs too).  Raises ``ValueError`` for an empty dict, an unknown
    name, or an input left out.
    """
    init_names = {i.name for i in model.graph.initializer}
    inputs = [i.name for i in model.graph.input if i.name not in init_names]
    shapes = {n: list(v) for n, v in (input_shape_dict or {}).items()}
    if not shapes:
        raise ValueError(
            f"input_shape_dict must give a shape for every model input {inputs}; "
            "pass e.g. {name: [1, 3, 224, 224]}."
        )
    unknown = [n for n in shapes if n not in inputs]
    if unknown:
        raise ValueError(
            f"input_shape_dict names {unknown}, which are not inputs of the model "
            f"(inputs: {inputs})."
        )
    missing = [n for n in inputs if n not in shapes]
    if missing:
        raise ValueError(f"input_shape_dict is missing a shape for model input(s) {missing}.")
    return shapes


def _check_model_arguments(model_path, mod, params) -> None:
    """Check the ``(model_path, input_shape_dict)`` / ``(mod, params)`` pairing, as in neo-tvm."""
    import tvm

    if model_path is None and mod is None:
        raise ValueError(
            "Pass either model_path (an .onnx file, with input_shape_dict) or mod "
            "(a Relax IRModule, with params for any unbound weights)."
        )
    if model_path is not None and mod is not None:
        raise ValueError("Pass either model_path or mod, not both.")
    if model_path is not None:
        if not isinstance(model_path, (str, Path)):
            raise ValueError(
                f"model_path must be the path of an .onnx file, got {type(model_path).__name__}; "
                "pass a Relax module as mod=."
            )
        if params is not None:
            raise ValueError(
                "params only applies to mod; an ONNX model carries its own weights."
            )
    elif not isinstance(mod, tvm.IRModule):
        raise ValueError(
            f"mod must be a tvm.IRModule, got {type(mod).__name__}; "
            "pass the path of an .onnx file as model_path=."
        )


def _require_main(mod) -> None:
    if "main" not in [gv.name_hint for gv in mod.get_global_vars()]:
        raise ValueError(
            "The Relax module has no function named 'main'; rename the entry point to "
            "'main' (with_attr('global_symbol', 'main'))."
        )


def _check_params_bound(mod) -> None:
    """Raise ``ValueError`` if ``main`` still takes its weights as inputs.

    A Relax module must carry its weights as constants.  ``main`` records how
    many of its params are real inputs in ``num_input``; any param past that is
    a weight nobody bound, and the build would silently expect it as an extra
    runtime input.  A module without ``num_input`` cannot be checked.
    """
    attrs = mod["main"].attrs
    if attrs is None or "num_input" not in attrs:
        return
    num_input = int(attrs["num_input"])
    extra = [p.name for p in mod["main"].params[num_input:]]
    if extra:
        raise ValueError(
            f"main takes {len(extra)} param(s) beyond its {num_input} runtime "
            f"input(s): {extra}. Pass them as params={{name: array}}, or bind them into "
            "the module with relax.transform.BindParams('main', params)(mod)."
        )


def _bind_params(mod, params):
    """Bind ``params`` into ``main`` of ``mod``, checking every name is an unbound param."""
    from tvm import relax

    unbound = [p.name for p in mod["main"].params]
    unknown = [getattr(k, "name", k) for k in params if getattr(k, "name", k) not in unbound]
    if unknown:
        raise ValueError(
            f"params names {unknown}, which are not parameters of main that are still "
            f"unbound (parameters: {unbound})."
        )
    return relax.transform.BindParams("main", params)(mod)


def _load_module(model_path, input_shape_dict, mod=None, params=None):
    """Return the ``IRModule`` to compile, with its weights bound as constants.

    An ONNX file's initializers become constants.  A Relax ``mod`` gets
    ``params`` bound, then must have no unbound weights left.  Models with
    several runtime inputs need ``input_shape_dict`` to name them all; a Relax
    module ignores it.
    """
    if mod is not None:
        _require_main(mod)
        if params:
            mod = _bind_params(mod, params)
        _check_params_bound(mod)
        return mod

    import onnx

    from tvm.relax.frontend.onnx import from_onnx

    model = onnx.load(str(model_path))
    return from_onnx(model, shape_dict=_check_input_shapes(model, input_shape_dict))
