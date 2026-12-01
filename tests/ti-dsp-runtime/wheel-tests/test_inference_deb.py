"""Tests for the tvm-ti-c7x-inference .deb, beagley-ai's board runtime.

TestInferenceDebContents inspects the package built by
``build_wheel.sh --target deb`` with dpkg-deb on the host.
TestInferenceDebE2E installs it on the board with apt and runs a model
through C7xVirtualMachine from the installed package.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = [pytest.mark.quick]

_PY = "./usr/lib/python3/dist-packages"
_EXPECTED_FILES = {
    "./usr/lib/firmware/j722s-c71_0-fw",
    "./usr/bin/c7x_compute",
    "./usr/lib/aarch64-linux-gnu/libc7x_arm_runtime.so.1",
    "./usr/lib/aarch64-linux-gnu/libc7x_arm_runtime.so",
    "./usr/include/c7x/c7x_runtime.h",
    f"{_PY}/tvm/__init__.py",
    f"{_PY}/tvm/contrib/c7x/__init__.py",
    f"{_PY}/tvm/contrib/c7x/c7x_runtime.py",
    f"{_PY}/tvm/data/ti_dsp/paths.py",
}


def _find_deb():
    """The newest tvm-ti-c7x-inference .deb in the build or CI artifact dirs."""
    dirs = [Path.cwd() / "artifacts"]
    tvm_home = os.environ.get("TVM_HOME")
    if tvm_home:
        dirs += [Path(tvm_home) / "packaging/ti_dsp/staging-deb/dist", Path(tvm_home) / "artifacts"]
    dirs.append(Path(__file__).resolve().parents[3] / "packaging/ti_dsp/staging-deb/dist")
    debs = [p for d in dirs if d.is_dir() for p in d.glob("tvm-ti-c7x-inference_*_arm64.deb")]
    return max(debs, key=lambda p: p.stat().st_mtime) if debs else None


_DEB = _find_deb()
_skip_no_deb = pytest.mark.skipif(
    _DEB is None or shutil.which("dpkg-deb") is None,
    reason="no inference .deb (build_wheel.sh --target deb --board beagley-ai) or no dpkg-deb",
)


def _field(name):
    m = re.search(rf"^{name}: (.*)$", _dpkg_deb("-f"), re.M)
    assert m, f"no {name} field in the .deb"
    return m.group(1)


def _dpkg_deb(*args):
    assert _DEB is not None
    return subprocess.run(
        ["dpkg-deb", *args, str(_DEB)], check=True, capture_output=True, text=True
    ).stdout


@_skip_no_deb
class TestInferenceDebContents:
    """The package installs what the board needs, where the tests look for it."""

    def test_files(self):
        listing = _dpkg_deb("-c")
        paths = {line.split()[5] for line in listing.splitlines()}
        missing = _EXPECTED_FILES - paths
        assert not missing, f"missing from the .deb: {sorted(missing)}"
        # deploy.py copies the wheel's files into place; the .deb installs
        # them there itself.
        assert f"{_PY}/tvm/data/ti_dsp/deploy.py" not in paths
        assert not any(p.startswith("./usr/local/") for p in paths)

    def test_modes(self):
        modes = {line.split()[5]: line.split()[0] for line in _dpkg_deb("-c").splitlines()}
        assert modes["./usr/bin/c7x_compute"] == "-rwxr-xr-x"
        assert modes["./usr/lib/firmware/j722s-c71_0-fw"] == "-rw-r--r--"
        assert modes["./usr/lib/aarch64-linux-gnu/libc7x_arm_runtime.so"].startswith("l")

    def test_control(self):
        assert _field("Package") == "tvm-ti-c7x-inference"
        assert _field("Architecture") == "arm64"
        assert "python3-numpy" in _field("Depends")

    def test_version_matches_tvm(self):
        """The package version is TVM's, with the build number as the revision."""
        import tvm

        version = _field("Version")
        upstream = version.rsplit("-", 1)[0]
        assert tvm.__version__.startswith(upstream), (version, tvm.__version__)


# dsp-cpp is already on sys.path by now -- inserted by the top-level
# tests/ti-dsp-runtime/conftest.py, which pytest loads before this module.
from board_e2e import run_mlp_on_board  # noqa: E402
from dsp_utils import get_board_hostname, get_current_board  # noqa: E402


@_skip_no_deb
class TestInferenceDebE2E:
    """Install the .deb on beagley-ai with apt and run inference from it."""

    def test_mlp_inference_via_deb(self):
        if get_current_board() != "beagley-ai":
            pytest.skip("the .deb is beagley-ai's board runtime; run with --board beagley-ai")
        assert _DEB is not None
        # apt resolves python3-numpy and reinstalls when the version is
        # unchanged, so a rebuilt package still replaces the old files.
        install = (
            "subprocess.run(['apt-get', 'install', '-y', '-qq', '--reinstall', "
            "'{remote_dir}/" + _DEB.name + "'], check=True, "
            "env=dict(__import__('os').environ, DEBIAN_FRONTEND='noninteractive'))"
        )
        run_mlp_on_board(get_board_hostname(), [_DEB], install, "_deb_e2e_test")
