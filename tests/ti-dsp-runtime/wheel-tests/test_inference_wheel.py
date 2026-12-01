"""Tests for the ti_tvm (aarch64) wheel.

These tests verify the inference wheel's bundled artifacts and path
resolution.  Tests that load libc7x_arm_runtime.so or run inference
are skipped on x86 (the .so is aarch64-only).  Artifact tests are
skipped when running from a source tree.

The TestInferenceWheelE2E class compiles a model on the host, installs
the inference wheel on the board via SSH, and runs inference using
C7xVirtualMachine from the wheel-installed package. beagley-ai ships
its board runtime as a .deb instead; see test_inference_deb.py.
"""

import os
import platform
import subprocess
from pathlib import Path

import pytest

pytestmark = [pytest.mark.quick]

_IS_AARCH64 = platform.machine() in ("aarch64", "arm64")


def _has_bundled_firmware():
    """True when running from an installed wheel with firmware."""
    try:
        from tvm.data.ti_dsp.paths import get_ti_dsp_path

        return (get_ti_dsp_path() / "firmware" / "c7x_compute.out").exists()
    except ImportError:
        return False


_skip_source_tree = pytest.mark.skipif(
    not _has_bundled_firmware(),
    reason="Firmware artifacts only available in installed wheel",
)


class TestInferenceWheelContents:
    """Verify bundled artifacts in the inference wheel."""

    def test_c7x_runtime_imports(self):
        """C7xVirtualMachine must be importable without libtvm.so."""
        from tvm.contrib.c7x.c7x_runtime import C7xVirtualMachine

        assert C7xVirtualMachine is not None

    def test_paths_module_imports(self):
        """Path resolution module must be importable."""
        from tvm.data.ti_dsp.paths import get_ti_dsp_path

        assert get_ti_dsp_path().is_dir()

    @_skip_source_tree
    def test_firmware_bundled(self):
        """Firmware and ARM client must be in the data directory."""
        from tvm.data.ti_dsp.paths import get_ti_dsp_path

        fw_dir = get_ti_dsp_path() / "firmware"
        assert (fw_dir / "c7x_compute.out").exists(), "DSP firmware missing"
        assert (fw_dir / "c7x_compute").exists(), "ARM client missing"
        assert (fw_dir / "libc7x_arm_runtime.so").exists(), "ARM runtime missing"

    @_skip_source_tree
    def test_deploy_helper_bundled(self):
        """The on-board deploy helper (python3 -m tvm.data.ti_dsp.deploy)
        must ship in the data directory alongside the firmware it installs.
        """
        from tvm.data.ti_dsp.paths import get_ti_dsp_path

        assert (get_ti_dsp_path() / "deploy.py").exists(), "deploy helper missing"

    def test_arm_runtime_so_path_resolution(self):
        """find_c7x_arm_runtime_so returns path only on aarch64."""
        from tvm.data.ti_dsp.paths import find_c7x_arm_runtime_so

        result = find_c7x_arm_runtime_so()
        if _IS_AARCH64:
            assert result is not None
        else:
            assert result is None

    def test_compute_binary_path_resolution(self):
        """find_c7x_compute_binary returns path only on aarch64."""
        from tvm.data.ti_dsp.paths import find_c7x_compute_binary

        result = find_c7x_compute_binary()
        if _IS_AARCH64:
            assert result is not None
        else:
            assert result is None

    @_skip_source_tree
    def test_firmware_sizes_reasonable(self):
        """Bundled binaries must have non-trivial file sizes."""
        from tvm.data.ti_dsp.paths import get_ti_dsp_path

        fw_dir = get_ti_dsp_path() / "firmware"
        assert (fw_dir / "c7x_compute.out").stat().st_size > 1_000_000, (
            "Firmware too small — likely corrupt"
        )
        assert (fw_dir / "libc7x_arm_runtime.so").stat().st_size > 10_000, (
            "ARM runtime too small — likely corrupt"
        )


# ---------------------------------------------------------------------------
# E2E inference: compile on host, run on board via inference wheel
# ---------------------------------------------------------------------------


def _find_inference_wheel():
    """Find the aarch64 inference wheel in the build artifacts."""
    search_dirs = [
        Path.cwd() / "artifacts",
        Path.cwd() / "packaging" / "ti_dsp" / "staging-arm64" / "dist",
    ]
    tvm_home = os.environ.get("TVM_HOME")
    if tvm_home:
        search_dirs.append(Path(tvm_home) / "packaging" / "ti_dsp" / "staging-arm64" / "dist")
        search_dirs.append(Path(tvm_home) / "artifacts")
    for d in search_dirs:
        wheels = list(d.glob("ti_tvm-*aarch64.whl")) if d.is_dir() else []
        if wheels:
            return wheels[0]
    return None


def _board_reachable(board):
    """Check if the board is reachable via SSH."""
    try:
        result = subprocess.run(
            [
                "ssh",
                "-o",
                "ConnectTimeout=5",
                "-o",
                "StrictHostKeyChecking=no",
                f"root@{board}",
                "echo ok",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


# dsp-cpp is already on sys.path by now -- inserted by the top-level
# tests/ti-dsp-runtime/conftest.py, which pytest loads before this module.
from board_e2e import run_mlp_on_board  # noqa: E402
from dsp_utils import get_board_hostname, get_current_board  # noqa: E402

_BOARD = get_board_hostname()

_skip_no_wheel = pytest.mark.skipif(
    _find_inference_wheel() is None,
    reason="aarch64 inference wheel not found (build with: build_wheel.sh --target arm64)",
)
_skip_no_board = pytest.mark.skipif(
    not _BOARD or not _board_reachable(_BOARD),
    reason="--board not specified (required for wheel e2e hardware tests)"
    if not _BOARD
    else f"AM67A board ({_BOARD}) not reachable via SSH",
)


class TestInferenceWheelE2E:
    """Compile on host, install inference wheel on board, run inference."""

    @_skip_no_wheel
    @_skip_no_board
    def test_mlp_inference_via_wheel(self):
        """Compile MLP on host, run on the board using the inference wheel."""
        if get_current_board() == "beagley-ai":
            pytest.skip("beagley-ai's board runtime is the .deb (test_inference_deb.py)")
        wheel = _find_inference_wheel()
        # --no-deps: the board has no internet for PyPI
        install = (
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', "
            "'--force-reinstall', '--no-deps', '{remote_dir}/" + wheel.name + "'], check=True)"
        )
        run_mlp_on_board(_BOARD, [wheel], install, "_wheel_e2e_test")
