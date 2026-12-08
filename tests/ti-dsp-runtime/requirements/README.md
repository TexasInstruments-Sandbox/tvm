# Python requirements for the TI DSP build and test environment

Used by `build_tvm.sh --setup-venv` / `--setup-pyenv` and
`tests/ti-dsp-runtime/setup_test_env.sh`, so the native and Docker CI jobs get
the same packages. Install the three files in this order, one `uv pip install`
each:

```bash
uv pip install -r tests/ti-dsp-runtime/requirements/base.txt
uv pip install -r tests/ti-dsp-runtime/requirements/torch.txt
uv pip install -r tests/ti-dsp-runtime/requirements/models.txt
```

The order matters, and one requirements file can't express it:

- `base.txt` first, so numpy resolves from PyPI before the PyTorch index in
  `torch.txt` is in play.
- `models.txt` last, so ultralytics reuses the CPU torch from `torch.txt`
  instead of pulling a CUDA build from PyPI.

The patched `tvm-ffi` in `3rdparty/tvm-ffi` is not listed here: it is built
from source after `patches/apply.sh` (see `setup_test_env.sh`).
