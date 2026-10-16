"""Toolchain-free tests for tvm.contrib.c7x.host_run.run_host.

A stand-in executable copies input.bin to output.bin, so run_host must
return its inputs unchanged.
"""

import stat
import sys

import numpy as np
import pytest

pytestmark = [pytest.mark.quick]

host_run = pytest.importorskip("tvm.contrib.c7x.host_run")


def _make_exe(path, body):
    path.write_text(f"#!{sys.executable}\n{body}\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


@pytest.fixture
def echo_exe(tmp_path):
    return _make_exe(
        tmp_path / "cg_dsp",
        "import shutil; shutil.copyfile('input.bin', 'output.bin')",
    )


def test_run_host_single_output(echo_exe):
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    out = host_run.run_host(echo_exe, x)
    np.testing.assert_array_equal(out, x)
    assert out.dtype == np.float32


def test_run_host_multiple_outputs(echo_exe, tmp_path):
    a = np.arange(6, dtype=np.int8).reshape(2, 3)
    b = np.ones((4,), dtype=np.float32)
    work = tmp_path / "run"
    outs = host_run.run_host(echo_exe, a, b, working_dir=work)
    assert isinstance(outs, list) and len(outs) == 2
    np.testing.assert_array_equal(outs[0], a)
    np.testing.assert_array_equal(outs[1], b)
    assert (work / host_run.INPUT_BIN_FILE).exists()


def test_run_host_package_wrapper(echo_exe):
    from tvm.contrib.c7x import run_host

    x = np.zeros((2,), dtype=np.float32)
    np.testing.assert_array_equal(run_host(echo_exe, x), x)


def test_run_host_no_inputs(echo_exe):
    with pytest.raises(ValueError, match="at least one input"):
        host_run.run_host(echo_exe)


def test_run_host_failure(tmp_path):
    exe = _make_exe(tmp_path / "cg_dsp", "import sys; sys.exit(3)")
    with pytest.raises(RuntimeError, match="code 3"):
        host_run.run_host(exe, np.zeros((1,), dtype=np.float32))


def test_run_host_ignores_stale_output(echo_exe, tmp_path):
    """An output.bin left by an earlier run must not be returned."""
    work = tmp_path / "run"
    host_run.run_host(echo_exe, np.zeros((1,), dtype=np.float32), working_dir=work)
    noop = _make_exe(tmp_path / "noop", "pass")
    with pytest.raises(FileNotFoundError):
        host_run.run_host(noop, np.zeros((1,), dtype=np.float32), working_dir=work)
