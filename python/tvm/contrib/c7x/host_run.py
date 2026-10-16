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
"""Run a C7x host-emulation executable (``cg_dsp``) and exchange tensors.

The executable reads ``input.bin`` and writes ``output.bin`` in its working
directory. Both use the tensor file format: a header (magic ``TVMT``,
version, tensor count) followed, for each tensor, by ndim, shape, DLPack
dtype code and bits, byte size and the raw data, all little-endian.

Needs only numpy, so it works from the installed compile wheel.
"""

import struct
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

TENSOR_FILE_MAGIC = 0x54564D54  # "TVMT"
TENSOR_FILE_VERSION = 1

INPUT_BIN_FILE = "input.bin"
OUTPUT_BIN_FILE = "output.bin"

# (DLPack type code, bits) <-> numpy dtype. Codes: 0 int, 1 uint, 2 float.
_DTYPE_TO_DLPACK = {
    np.dtype(np.int8): (0, 8),
    np.dtype(np.int16): (0, 16),
    np.dtype(np.int32): (0, 32),
    np.dtype(np.int64): (0, 64),
    np.dtype(np.uint8): (1, 8),
    np.dtype(np.uint16): (1, 16),
    np.dtype(np.uint32): (1, 32),
    np.dtype(np.uint64): (1, 64),
    np.dtype(np.float16): (2, 16),
    np.dtype(np.float32): (2, 32),
    np.dtype(np.float64): (2, 64),
}
_DLPACK_TO_DTYPE = {v: k for k, v in _DTYPE_TO_DLPACK.items()}


def write_tensors_to_file(tensors: List[np.ndarray], filename: Union[str, Path]) -> None:
    """Write numpy arrays to a tensor file."""
    with open(filename, "wb") as f:
        f.write(struct.pack("<III", TENSOR_FILE_MAGIC, TENSOR_FILE_VERSION, len(tensors)))
        for tensor in tensors:
            arr = np.ascontiguousarray(tensor)
            if arr.dtype not in _DTYPE_TO_DLPACK:
                raise ValueError(f"Unsupported dtype: {arr.dtype}")
            code, bits = _DTYPE_TO_DLPACK[arr.dtype]
            data = arr.tobytes()
            f.write(struct.pack("<i", arr.ndim))
            for dim in arr.shape:
                f.write(struct.pack("<q", dim))
            f.write(struct.pack("<iiq", code, bits, len(data)))
            f.write(data)


def read_tensors_from_file(filename: Union[str, Path]) -> List[np.ndarray]:
    """Read numpy arrays from a tensor file."""
    with open(filename, "rb") as f:
        magic, version, count = struct.unpack("<III", f.read(12))
        if magic != TENSOR_FILE_MAGIC:
            raise ValueError(
                f"Invalid magic number: 0x{magic:08X} (expected 0x{TENSOR_FILE_MAGIC:08X})"
            )
        if version != TENSOR_FILE_VERSION:
            raise ValueError(f"Unsupported version: {version} (expected {TENSOR_FILE_VERSION})")
        tensors = []
        for _ in range(count):
            (ndim,) = struct.unpack("<i", f.read(4))
            shape = struct.unpack(f"<{ndim}q", f.read(8 * ndim)) if ndim else ()
            code, bits, size = struct.unpack("<iiq", f.read(16))
            dtype = _DLPACK_TO_DTYPE.get((code, bits))
            if dtype is None:
                raise ValueError(f"Unsupported dtype: code={code}, bits={bits}")
            data = f.read(size)
            if len(data) != size:
                raise ValueError(f"Unexpected EOF: read {len(data)} bytes, expected {size}")
            tensors.append(np.frombuffer(data, dtype=dtype).reshape(shape).copy())
    return tensors


def run_dsp_host(
    executable: Union[str, Path], working_dir: Optional[Union[str, Path]] = None
) -> Union[np.ndarray, List[np.ndarray]]:
    """Run a host-emulation executable and return its outputs.

    The executable runs in ``working_dir`` (default: its own directory), where
    it reads ``input.bin`` and writes ``output.bin``. Returns a single array
    for one output, else a list.
    """
    executable = Path(executable).resolve()
    working_dir = Path(working_dir).resolve() if working_dir else executable.parent
    output_path = working_dir / OUTPUT_BIN_FILE
    # The harness exits 0 even when it fails to write output.bin, so a stale
    # file from an earlier run would otherwise be returned as this run's result.
    output_path.unlink(missing_ok=True)

    result = subprocess.run(
        [str(executable)], cwd=working_dir, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        detail = result.stderr or result.stdout[-2000:]
        raise RuntimeError(f"Host execution failed (code {result.returncode}): {detail}")

    if not output_path.exists():
        raise FileNotFoundError(
            f"Output file not found: {output_path}. "
            "The executable may not have written output correctly."
        )
    outputs = read_tensors_from_file(output_path)
    if not outputs:
        raise ValueError("No tensors found in output file")
    return outputs[0] if len(outputs) == 1 else outputs


def run_host(
    executable: Union[str, Path],
    *inputs: np.ndarray,
    working_dir: Optional[Union[str, Path]] = None,
) -> Union[np.ndarray, List[np.ndarray]]:
    """Run inference with a host-emulation executable.

    The host counterpart of ``C7xVirtualMachine.run_nocopy(*inputs)``: takes
    the model inputs as numpy arrays and returns a single array for one
    output, else a list. Unlike ``run_nocopy``, the outputs are owned copies.

    ``working_dir`` receives ``input.bin`` / ``output.bin``; by default a
    temporary directory is used and removed afterwards.
    """
    if not inputs:
        raise ValueError("run_host needs at least one input tensor")
    if working_dir is not None:
        working_dir = Path(working_dir)
        working_dir.mkdir(parents=True, exist_ok=True)
        write_tensors_to_file(list(inputs), working_dir / INPUT_BIN_FILE)
        return run_dsp_host(executable, working_dir=working_dir)
    with tempfile.TemporaryDirectory(prefix="c7x_host_run_") as tmp:
        write_tensors_to_file(list(inputs), Path(tmp) / INPUT_BIN_FILE)
        return run_dsp_host(executable, working_dir=tmp)
