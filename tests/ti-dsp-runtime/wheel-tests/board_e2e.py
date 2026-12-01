"""Board end-to-end check shared by the inference wheel and .deb tests.

Compiles a small MLP on the host, copies the module, its input and the
host reference to the board with the package under test, installs the
package there, and runs the module with C7xVirtualMachine.
"""

import json
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).parent


def _compile_mlp():
    """Return (lib0.out path, input, CPU reference) for a 64-32-8 MLP."""
    sys.path.insert(0, str(_HERE.parent / "dsp-tests"))
    sys.path.insert(0, str(_HERE.parent / "dsp-cpp"))
    from dsp_utils import build_dsp_dynmod, compile_for_dsp
    from model_utils import create_mlp_model

    import tvm
    from tvm import relax

    tvm_mod, _, _ = create_mlp_model(input_size=64, hidden_size=32, output_size=8)

    ex = relax.build(tvm_mod, target=tvm.target.Target("llvm"))
    vm = relax.VirtualMachine(ex, tvm.cpu())
    np.random.seed(42)
    inp = np.random.randn(1, 64).astype(np.float32)
    ref_out = vm["main"](inp)
    if hasattr(ref_out, "__getitem__") and not hasattr(ref_out, "numpy"):
        ref_out = ref_out[0]
    ref = ref_out.numpy()

    gen_dir = Path(tempfile.mkdtemp(prefix="board_e2e_gen_"))
    compile_for_dsp(tvm_mod, "c_static_lib -mcpu=c7x -use-cpp-api=1", output_dir=gen_dir)
    build_dir = Path(tempfile.mkdtemp(prefix="board_e2e_build_"))
    weights = gen_dir / "weights.bin"
    lib0 = build_dsp_dynmod(
        generated_dir=gen_dir,
        build_dir=build_dir,
        weights_file=weights if weights.exists() else None,
    )
    inp_path = gen_dir / "inp.bin"
    ref_path = gen_dir / "ref.bin"
    inp_path.write_bytes(np.ascontiguousarray(inp).tobytes())
    ref_path.write_bytes(np.ascontiguousarray(ref).tobytes())
    return lib0, inp_path, ref_path


def run_mlp_on_board(board, packages, install_stmt, remote_name):
    """Install ``packages`` on ``board`` with ``install_stmt``, then run the MLP.

    ``install_stmt`` is one Python statement run on the board before the
    import, with ``subprocess`` and ``sys`` imported and ``{remote_dir}``
    replaced by the directory the files were copied to.
    """
    lib0, inp_path, ref_path = _compile_mlp()
    remote = f"root@{board}"
    remote_dir = f"/tmp/{remote_name}"
    subprocess.run(
        [
            "ssh",
            "-o",
            "StrictHostKeyChecking=no",
            remote,
            f"rm -rf {remote_dir} && mkdir -p {remote_dir}",
        ],
        check=True,
        timeout=10,
    )
    for local in [lib0, inp_path, ref_path, *packages]:
        subprocess.run(
            ["scp", "-q", str(local), f"{remote}:{remote_dir}/"], check=True, timeout=120
        )

    # No so_path: C7xVirtualMachine must find the runtime library the
    # package installed.
    script = f"""
import subprocess, sys, json
import numpy as np

{install_stmt.replace("{remote_dir}", remote_dir)}

from tvm.contrib.c7x import C7xVirtualMachine

vm = C7xVirtualMachine('{remote_dir}/lib0.out')
inp = np.frombuffer(open('{remote_dir}/inp.bin','rb').read(), dtype='float32').reshape(1,64)
ref = np.frombuffer(open('{remote_dir}/ref.bin','rb').read(), dtype='float32').reshape(1,8)

out = vm.run_nocopy(inp)
max_diff = float(np.max(np.abs(out - ref)))
cycles = vm.last_cycles
vm.close()

r = {{'max_diff': max_diff, 'cycles': cycles, 'shape': list(out.shape)}}
print(json.dumps(r))
"""
    result = subprocess.run(
        ["ssh", "-o", "ConnectTimeout=10", remote, f"python3 -c {shlex.quote(script)}"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, (
        f"Remote inference failed (rc={result.returncode}):\n"
        f"stdout: {result.stdout}\nstderr: {result.stderr}"
    )
    for line in reversed(result.stdout.strip().splitlines()):
        if line.strip().startswith("{"):
            r = json.loads(line)
            break
    else:
        pytest.fail(f"No JSON output:\nstdout: {result.stdout}\nstderr: {result.stderr}")

    assert r["shape"] == [1, 8], f"Wrong shape: {r['shape']}"
    assert r["max_diff"] < 1e-3, f"max diff {r['max_diff']:.6f} exceeds 1e-3"
    assert r["cycles"] > 0, "No cycle count reported"
