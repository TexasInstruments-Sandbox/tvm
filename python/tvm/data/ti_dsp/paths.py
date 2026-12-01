"""Path resolution for bundled TI DSP artifacts.

When ti_tvm is installed from a wheel, DSP binaries live
under tvm/data/ti_dsp/ in the installed package.  Each find_*()
function checks the bundled location first. The board-side lookups
(the ARM runtime library, the c7x_compute CLI and the C++ API headers)
then fall back to the system locations the BeagleY-AI .deb installs to,
or a /usr/local deploy puts them in, and return None only if neither has
the artifact.
"""

import ctypes.util
import os
import platform
import shutil
from pathlib import Path
from typing import List, Optional

_DATA_DIR = Path(__file__).resolve().parent
_IS_AARCH64 = platform.machine() in ("aarch64", "arm64")
_SYSTEM_INCLUDE_DIRS = (Path("/usr/include/c7x"), Path("/usr/local/include/c7x"))


def get_ti_dsp_path() -> Path:
    """Return the root of the bundled TI DSP data directory."""
    return _DATA_DIR


def find_c7x_arm_runtime_so() -> Optional[str]:
    """Find libc7x_arm_runtime.so: the bundled copy, else the system one.

    Returns None on x86 hosts because the .so is an aarch64 binary that
    cannot be loaded via ctypes on x86.  On aarch64 (i.e. running
    directly on the board) the bundled path is returned if present,
    otherwise the library the dynamic loader finds (a .deb install or a
    /usr/local deploy registered with ldconfig).
    """
    if not _IS_AARCH64:
        return None
    bundled = _DATA_DIR / "firmware" / "libc7x_arm_runtime.so"
    if bundled.exists():
        return str(bundled)
    return ctypes.util.find_library("c7x_arm_runtime")


def find_c7x_compute_binary() -> Optional[str]:
    """Find the c7x_compute ARM CLI: the bundled copy, else the one on PATH.

    Returns None on x86 hosts because the binary is an aarch64 ELF
    executable that cannot be exec'd there (same gating as
    find_c7x_arm_runtime_so()).
    """
    if not _IS_AARCH64:
        return None
    bundled = _DATA_DIR / "firmware" / "c7x_compute"
    if bundled.exists():
        return str(bundled)
    # /usr/local/bin is where a deploy puts it; it is not on PATH for
    # non-interactive shells on the Arago images (j722s, am62d).
    path = os.environ.get("PATH", "") + os.pathsep + "/usr/local/bin"
    return shutil.which("c7x_compute", path=path)


def find_c7x_include_dir() -> Optional[Path]:
    """Find the include directory for the C7x C++ API.

    Contains c7x_runtime.h and its DLPack dependency. Unlike
    find_c7x_arm_runtime_so(), this is architecture-independent (headers
    are text) so it is returned regardless of host arch. Suitable for
    passing to a C++ compiler as -I. Falls back to /usr/include/c7x,
    where the BeagleY-AI .deb installs them.
    """
    for candidate in (_DATA_DIR / "include", *_SYSTEM_INCLUDE_DIRS):
        if (candidate / "c7x_runtime.h").exists():
            return candidate
    return None


def find_dsp_runtime_dir() -> Optional[Path]:
    """Find the DSP runtime directory for dynmod builds.

    Returns the bundled data directory if it contains the dynmod
    CMakeLists.txt, otherwise returns the source tree path if
    TVM_HOME is set.
    """
    if (_DATA_DIR / "dynmod" / "CMakeLists.txt").exists():
        return _DATA_DIR
    tvm_home = os.environ.get("TVM_HOME")
    if tvm_home:
        src = Path(tvm_home) / "src" / "runtime" / "ti_dsp"
        if src.is_dir():
            return src
    return None


def bundled_tidl_tools_dir() -> Path:
    """The TIDL tools directory inside the package: tvm/data/ti_dsp/tidl.

    Staged by packaging/ti_dsp/stage_tidl_tools.sh, from build_wheel.sh for a
    wheel or from build_runtime.sh tidl-tools for a source tree. It may not
    exist (a --tidl OFF wheel, or a source tree that has not been staged);
    see tvm.relax.backend.tidl.tools.
    """
    return _DATA_DIR / "tidl"


def find_host_harness_dir() -> Optional[Path]:
    """Find the bundled c7x_host build harness (dsp-cpp: main_dsp.cpp, io/,
    CMakeLists.txt), staged by build_wheel.sh."""
    bundled = _DATA_DIR / "host"
    if (bundled / "CMakeLists.txt").exists():
        return bundled
    return None


def read_firmware_manifest(firmware_dir: Optional[Path] = None) -> Optional[dict]:
    """Read the manifest recording how the bundled firmware was built.

    Keys: board, soc, ddr (None on am62d), tidl, tidl_kernels, mmalib. Returns
    None when there is no manifest (e.g. firmware not shipped).
    """
    import json

    path = (firmware_dir or _DATA_DIR / "firmware") / "manifest.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


# Points at the manifest of the firmware actually deployed on the board: a
# manifest.json file, or the firmware build directory holding one.
FIRMWARE_MANIFEST_ENV = "TVM_C7X_FIRMWARE_MANIFEST"


def _source_firmware_dir() -> Optional[Path]:
    """firmware/c7x/dsp in a source tree: $TVM_HOME, else the checkout this
    module lives in (python/tvm/data/ti_dsp -> repo root)."""
    roots = []
    if os.environ.get("TVM_HOME"):
        roots.append(Path(os.environ["TVM_HOME"]))
    roots.append(_DATA_DIR.parents[3])
    for root in roots:
        fw = root / "src" / "runtime" / "ti_dsp" / "firmware" / "c7x" / "dsp"
        if fw.is_dir():
            return fw
    return None


def find_firmware_manifests(board: Optional[str] = None) -> List[Path]:
    """Locate the manifest(s) of the firmware the compiled code will run on.

    Sources, first one that yields anything wins:

    1. ``$TVM_C7X_FIRMWARE_MANIFEST`` (a ``manifest.json`` or a directory
       containing one). An explicit setting that does not exist raises
       ``FileNotFoundError``.
    2. The manifest bundled in the installed wheel.
    3. In a source tree, every ``firmware/c7x/dsp/build*/manifest.json``
       built for ``board`` (all boards when ``board`` is None). Several are
       returned when that board's firmware was built more than once (e.g.
       with and without TIDL); the caller has to disambiguate.

    Returns an empty list when no manifest is found.
    """
    import json

    env = os.environ.get(FIRMWARE_MANIFEST_ENV)
    if env:
        path = Path(env)
        if path.is_dir():
            path = path / "manifest.json"
        if not path.is_file():
            raise FileNotFoundError(f"{FIRMWARE_MANIFEST_ENV}={env}: no manifest.json there")
        return [path]

    bundled = _DATA_DIR / "firmware" / "manifest.json"
    if bundled.is_file():
        return [bundled]

    fw_dir = _source_firmware_dir()
    if fw_dir is None:
        return []
    found = []
    for path in sorted(fw_dir.glob("build*/manifest.json")):
        try:
            manifest_board = json.loads(path.read_text()).get("board")
        except (OSError, ValueError):
            continue
        if board is None or manifest_board == board:
            found.append(path)
    return found
