# Quantized Model Sweep

End-to-end tests for INT8-quantized TorchVision and YOLO models (PT2E
`C7xMMAQuantizer`) on the TVM `c_static_lib` backend, with and without MMALIB
offload, on C7x host emulation and real hardware (AM67A and BeagleY-AI).
Located at `tests/ti-dsp-runtime/quantized/`.

## Running

```bash
cd tests/ti-dsp-runtime
export TI_CGT_C7000_PATH=<path to TI C7000 CGT>

# One model, host emulation
pytest --rootdir=. quantized/test_quantized_resnet.py -v --dsp-mode=c7x_host --mmalib

# One model, AM67A hardware
pytest --rootdir=. quantized/test_quantized_resnet.py -v --dsp-mode=c7x_dload --board j722s-evm --mmalib

# One model, BeagleY-AI hardware
pytest --rootdir=. quantized/test_quantized_yolo.py \
    -v --dsp-mode=c7x_dload --board beagley-ai --mmalib -k yolo26n

# Full TorchVision classification sweep, one model
pytest --rootdir=. "quantized/test_quantized_torchvision.py::test_quantized_torchvision_dsp[resnet50]" \
    -v --dsp-mode=c7x_dload --board j722s-evm --mmalib

# Standalone script
python quantized/test_quantized_resnet.py --dsp-mode c7x_host --mmalib
```

`c7x_dload` tests talk to real DSP hardware and require `--board
<j722s-evm|beagley-ai>` (no default -- omitting it is an error, since the
codegen target and the SSH deploy host both depend on it): run them one at
a time, in the foreground, never in the background or concurrently (single
DSP core; conflicts hang the firmware and require a board reboot/power
cycle). BeagleY-AI firmware is built without TIDL's standalone kernels, so
the `c_static_lib` target string needs `-tidl-kernels=0`; `get_target_string()`
in `dsp-cpp/dsp_utils.py` adds this automatically for `--board beagley-ai`.
AM62D firmware links the kernels by default; pass `--tidl-kernels=0` for one
built `--tidl-kernels OFF`.

## Test files

| File | Model(s) | Status |
|------|----------|--------|
| `test_quantized_resnet.py` | ResNet-18 | PASS |
| `test_quantized_resnext101.py` | ResNeXt-101 (32x8d) | PASS |
| `test_quantized_googlenet.py` | GoogLeNet | PASS |
| `test_quantized_inception_v3.py` | InceptionV3 | PASS |
| `test_quantized_mobilenet_v2.py` | MobileNetV2 | PASS |
| `test_quantized_mobilenet_v3.py` | MobileNetV3-Large | PASS |
| `test_quantized_shufflenet_v2.py` | ShuffleNetV2 (x0.5) | PASS |
| `test_quantized_yolo.py` | YOLOv5n/s, YOLOv8n/s, YOLO26n (object detection) | PASS, all 5 (see below) |
| `test_quantized_torchvision.py` | All 80 TorchVision ImageNet classifiers, via `cl_torchvision.py`'s dynamic loader | see sweep below |

The first 7 use `model_utils.py`'s per-model `create_quantized_*_model`
functions (hardcoded torchvision import, PT2E via `_quantize_classifier`).
They calibrate on the 12 images in `quantized/calib_images/` and run the
DSP on `tests/cstatic/test_images/dog.jpg`, which is not in that set; both
go through the weights' own preprocessing. `test_quantized_torchvision.py`
instead cross-imports `tests/cstatic/cl_torchvision.py` (model loading +
correct per-model preprocessing) and `pt2e-tests/pt2e_utils.py`
(`e2e_quantize_and_import`) directly, so it covers
whatever TorchVision model `cl_torchvision.py` can load without needing a
dedicated function per model.

All of these run with MMALIB offload. Only `test_quantized_resnet.py` also
runs without `--mmalib`, as the one model-level check of the generic int8
path; the other classifier tests skip without it (`MMALIB_ONLY_REASON` in
`model_utils.py`), as YOLO already did. BeagleY-AI and J722S firmware always
link MMALIB, the generic int8 conv path is covered more cheaply by the
`dsp-tests` conv tests, and compiling it for a whole network is slow.

The 7 classifier tests compare the DSP output with the fake-quant
reference using `atol` = twice the largest difference measured on
`c7x_host` and BeagleY-AI, rounded up to a multiple of 0.25 (`_ATOL` in
each file, `rtol=0`), and also require the same top-1 class. Host and
board outputs are bit-identical for these models, so one value covers
both. Re-measure and update `_ATOL` when a change legitimately moves the
numbers (calibration set, quantizer, kernel rounding).

## `test_quantized_yolo.py` status

All 5 models pass on `c7x_host` and BeagleY-AI hardware (`--board
beagley-ai`); v5n/s and v8n/s were also previously verified on AM67A.
They calibrate on the 12 images in `quantized/calib_images/` and run on
`tests/cstatic/test_images/car.jpg` (a car and people, not in that set),
all resized to 320x320 without letterboxing.

Two comparison strategies, by output shape -- follow whichever matches
for any future detection model:

- **YOLOv5n/s, YOLOv8n/s**: raw per-anchor tensor (`[1, 4+nc,
  num_anchors]`, no NMS), mixing small-magnitude box regression with
  bounded-range class scores in the same tensor -- an element-wise bound
  doesn't work here, so pass/fail uses cosine similarity against the
  PyTorch fake-quantized reference (`>= 0.998`; the four models measure
  0.9993-0.9996).
- **YOLO26n**: runs the real NMS-free "one2one" head, which does an
  internal `topk` and returns already-*selected* detections
  (`[1, 300, 6]`). A near-tied class score can legitimately make the DSP
  and the fake-quant reference pick a different anchor at the selection
  boundary -- both correct, but a different row at that index -- so this
  one uses greedy IoU+class matching (`_match_fraction`) against the
  reference set instead (`>= 0.60`; it measures 0.82).

Getting YOLO26n running required a DSP `topk` kernel
(`src/runtime/ti_dsp/kernels/c7x_topk.cpp`, `relax.topk` has no other
DSP-compilable lowering) plus PT2E frontend/quantizer fixes for models
with `topk`-heavy postprocessing -- see git history around the YOLO26
bring-up if a future model hits the same class of issue. Bringing this
up on BeagleY-AI also caught a model-agnostic MMALIB bug: PT2E's
`reshape(Constant)` conv bias wasn't being resolved, so every
MMALIB-offloaded conv in this whole suite was silently running with
zero bias -- fixed via `_resolve_constant_tensor` in
`ti_mmalib_legalize.py`.

## `test_quantized_torchvision.py` sweep status

80 candidate TorchVision classification models. 13 are excluded outright
(never run) -- see the corresponding `_EXCLUDED_*` set in
`test_quantized_torchvision.py` for the exact model list:

| Reason | Count | Set |
|---|---|---|
| Int8 weight size alone exceeds the 256 MiB DLOAD DDR heap | 4 | `_EXCLUDED_WEIGHT_SIZE` |
| Runtime DDR pool exhaustion at a late layer (not weight size) | 8 | `_EXCLUDED_DDR_OOM` |
| TVM pass bug hit after quantization, not root-caused | 1 | `_EXCLUDED_QUANT_BUG` |

All of the remaining 67 pass on `c7x_dload` with MMALIB on BeagleY-AI (full
sweep 2026-11-20, firmware service 5.2.0, firmware and modules built with cl7x
6.2.1.LTS, 8-bit MMALIB conv requant multipliers).

Each model must give the reference's top-1 class, or a class the reference
scores within `_TOP1_TIE` (0.25) of it, and, with MMALIB, stay within
`_MAX_ABS_DIFF` (8.5) of its logits. The tie allowance is for references that
can't separate two classes themselves: on `dog.jpg` the references of
efficientnet_v2_s, _m and _l score classes 258 and 259 equal and vgg13_bn's
0.087 apart, and with the 8-bit multiplier efficientnet_v2_s and vgg13_bn pick
the other class at logit cosines of 0.9975 and 0.9996. The logits are compared as floats. The
bound is set like the per-model tests' `_ATOL`: twice the largest difference of
a passing model outside `_KNOWN_FAILURES` on `c7x_host` and BeagleY-AI, rounded
up to a multiple of 0.25.
It catches a miscompile that leaves top-1 intact; it doesn't measure precision.
For that, each run adds or replaces the model's row in
`results/sweep_metrics.csv` (under `$WORKSPACE`, default the working directory,
beside `cycles.csv`):

| Column | Meaning |
|---|---|
| `top1_match`, `ref_top1`, `dsp_top1` | Top-1 class of the reference and the DSP |
| `ref_margin` | The reference's top-1 logit minus its second: a small margin marks a near-tie |
| `dsp_top1_gap` | The reference's top-1 logit minus its logit for the DSP's top-1 (0 when they match); at most `_TOP1_TIE` to pass |
| `max_abs_diff`, `cosine` | Of the DSP and reference logits |
| `cycles` | DSP cycles, on hardware only |

### Known failures

`_KNOWN_FAILURES` lists the models that fail the check, or pass it only because
the reference's top-1 margin exceeds a known DSP error, the modes they do so in,
and what was measured. In those modes a failure is reported as xfail with that
reason; the model still runs and records its metrics, and a pass is a pass. Remove
an entry once its model's logits match the reference.

There are none at present. `alexnet` was listed until 2026-11-18: on firmware
built with cl7x 5.0.1, MMALIB's `matrixMatrixMultiplyBias` returned mostly
zeros for FC1 (9216x4096) unless another `matmulBias` call ran just before it
(top-1 331 vs 258, cosine 0.75; `c7x_host` matched). It doesn't reproduce on
firmware built with 6.2.1.LTS, which doesn't show that the cause is gone; if
`alexnet` fails on the board again, check FC1 first.

### Notes on specific cases

- **`_EXCLUDED_DDR_OOM` (8 models)** all fail identically
  (`c7x: INFER failed: status=-11` / `Function call failed`) -- despite
  looking segfault-like, this is genuine DDR pool (`DDR_C7X_1_LOCAL_HEAP`,
  352 MiB) exhaustion at a late layer, confirmed via the allocator in
  `platform/common/memory_pool.c` (not a leak). Fixing needs an MMU/heap
  extension (the 16-region-descriptor cap is already full) and carries
  real DSP-hang risk from a bad region change; excluded rather than
  chased further. If any of these are ever re-enabled, note that
  `swin_v2_*` additionally needs `ConstReachability`
  (`ti_c7x_const_reachability.py`) for an unrelated compile-time
  segfault in constant-folding, already fixed but worth knowing about.
- **MMALIB conv2d/depthwise geometry limits**: four real MMALIB
  hardware kernel limits (asymmetric stride+padding, unpadded "VALID"
  stride-1 convs, regular convs at stride above 2, and an
  MMA-panel-width/odd-feature-map limit on depthwise convs) are caught
  at compile time and declined to the scalar codegen path instead of
  aborting the DSP or, at stride 4 and above, computing wrong values
  for ConvNeXt's, Swin's and ViT's patch convs -- see
  `_check_conv2d_mmalib_constraints` and `_check_conv2d_row_kernel_geometry`
  (`ti_mmalib_legalize.py`) and `_check_dwconv2d_geometry`
  (`ti_mmalib_qdq_dwconv.py`) for the exact rules, and
  `unit-tests/test_mmalib_qdq_geometry_decline.py` and
  `mmalib-tests/test_mmalib_conv2d_stride_dsp.py` for regression coverage.
- **Native cl7x compile time** for `swin_s`/`swin_t`/`vit_b_16`/
  `vit_b_32` is slow -- up to ~12 min for `vit_b_16`, genuine `cg7x`
  codegen compute (not a hang) -- give these extra timeout headroom
  rather than treating "no output for N minutes" as stuck.

## Shared infrastructure

| Function | Location | Purpose |
|---|---|---|
| `QuantRecipe`, `quantize_with_recipe` | `tests/ti-dsp-runtime/dsp-cpp/quant_recipe.py` | Named quantizer settings and calibration source, and the shared export → `prepare_pt2e` → calibrate → `convert_pt2e` step. `BASELINE_CALIB_IMAGES` (the 12 images in `calib_images/`) is used by the 7 per-model files and the YOLO test; `BASELINE_TEST_IMAGE` (the test input) by `test_quantized_torchvision.py` and the pt2e MobileNetV2 test. Recipes calibrate only on images in the repo; datasets used to measure accuracy stay out of them |
| `_pt2e_quantize` | `model_utils.py` | Export → calibrate with a `QuantRecipe` → import into TVM; used by the 7 per-model files and the YOLO test |
| `_quantize_classifier` | `model_utils.py` | Calibrates a TorchVision classifier on `calib_images/` and returns the held-out `dog.jpg` as its input; used by the 7 per-model files |
| `load_model_with_preprocessing`, `load_image`, `get_all_classification_models` | `tests/cstatic/cl_torchvision.py` | Dynamic model loading with correct per-model preprocessing; cross-imported by `test_quantized_torchvision.py` |
| `e2e_quantize_and_import` | `tests/ti-dsp-runtime/pt2e-tests/pt2e_utils.py` | Full quantize→import pipeline; cross-imported by `test_quantized_torchvision.py` |

## Measuring accuracy

The tests above compare the DSP with PyTorch on one image, which says nothing
about accuracy. `tests/ti-dsp-runtime/accuracy/evaluate.py` measures what
quantization costs: it runs the float model and the Q/DQ graph from
`convert_pt2e` on the same images, in PyTorch only, with no compile or board.

```bash
cd tests/ti-dsp-runtime
C7X_DATASETS_DIR=~/datasets python accuracy/evaluate.py resnet18 --n 5000 --out report.json
```

It needs ImageNetV2 MatchedFrequency under `C7X_DATASETS_DIR`, in the layout
described in `accuracy/eval_datasets.py`. Nothing downloads it, and no data or
file list belongs in this repository. Its images have the same terms of use as
ImageNet's.

- `top1_delta` is quantized minus float on the same images, and
  `top1_delta_stderr` is its standard error. Read the delta rather than the
  absolute accuracy, which isn't comparable with published ImageNet numbers.
- `top1_tied_quant` is how often the largest quantized logits tie. Ties break by
  lowest class index, as `np.argmax` does.
- `--recipe` picks a named `QuantRecipe`. `--calibrate-on-dataset N` calibrates
  on N held-out dataset images instead, as an analysis, not a recipe.

`accuracy/evaluate_board.py` measures the same on the board. It quantizes as
`evaluate.py` does, compiles as the sweep does, and runs the model on the first
`--n` images of the same split in one `C7xVirtualMachine` session, so the module
loads once:

```bash
cd tests/ti-dsp-runtime
C7X_DATASETS_DIR=~/datasets python accuracy/evaluate_board.py resnet18 \
    --board beagley-ai --n 200 --work /tmp/acc --out board.json
```

The report's `quant` and `board` hold `evaluate.py`'s metrics for the Q/DQ graph
and for the board, each against float, and `board_vs_quant` how closely the
board follows the Q/DQ graph. `--stage prepare` compiles and saves the inputs and
host logits under `--work`, and `--stage run` uses the board, so one model can
compile while the board runs another. Never run two `--stage run` at once on
one board.

Per-layer error and MMALIB coverage aren't measured yet. Its unit tests
(`accuracy/test_accuracy_harness.py`) need no dataset and aren't in a CI stage yet.

## Prerequisites

- TVM built with the `c_static_lib` backend (`TVM_HOME` set, `PYTHONPATH`
  includes `python/`)
- `TI_CGT_C7000_PATH` for DSP tests
- For `c7x_dload`: firmware deployed on the target board (`deploy-c7x.sh
  --board <j722s-evm|beagley-ai>`), and the matching `pytest --board
  <j722s-evm|beagley-ai>` -- both required, no default
- `--mmalib` fixture/flag (from `conftest.py`) selects the MMALIB target;
  omitting it runs the generic (non-MMALIB) int8 codegen path instead
