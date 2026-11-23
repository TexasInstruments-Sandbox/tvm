"""Unit tests for InjectMMALIBDMA — specifically the guard bytes computation.

The guard allocation at the start of the L2 SRAM region prevents the
streaming-engine backward prefetch from underflowing the L2 base address.
Its size is `pad_top * W_in * elem_bytes` when pad_top > 0, falling back
to 128 bytes when pad_top == 0.

Before the fix (Phase 2c code review), args[13] (stride_h) was read instead
of args[15] (pad_top) for both i8 and i16 conv2d.  With stride_h=1 and
pad_top=2 the guard would be 1*W_in instead of the correct 2*W_in.

These are pure-Python pass-level tests — no DSP hardware required.

Usage:
    pytest test_mmalib_inject_dma.py -v
"""

import tvm_ffi

import tvm
from tvm import tirx
from tvm.relax.transform import InjectMMALIBDMA

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_conv2d_primfunc(
    kernel_name: str,
    C_in: int,
    H_in: int,
    W_in: int,
    C_out: int,
    KH: int,
    KW: int,
    stride_h: int,
    stride_w: int,
    pad_top: int,
    pad_bottom: int,
    pad_left: int,
    pad_right: int,
):
    """Build the minimal TIR PrimFunc that InjectMMALIBDMA expects.

    The function body is a single:
        Evaluate(call_extern("int32", kernel_name, input, kernel, bias,
                             scale, shift, output, C_in, H_in, W_in, C_out,
                             KH, KW, stride_h, stride_w,
                             pad_top, pad_bottom, pad_left, pad_right))

    The pass inspects args[15] for pad_top (after the fix); before the fix
    it incorrectly read args[13] (stride_h).
    """
    # Buffer handles — the pass treats these as opaque pointers and does
    # not inspect their types, only passes them through to DMA calls.
    h_input = tirx.Var("input", "handle")
    h_kernel = tirx.Var("kernel", "handle")
    h_bias = tirx.Var("bias", "handle")
    h_scale = tirx.Var("scale", "handle")
    h_shift = tirx.Var("shift", "handle")
    h_output = tirx.Var("output", "handle")

    call = tirx.call_extern(
        "int32",
        kernel_name,
        h_input,          # args[1]
        h_kernel,         # args[2]
        h_bias,           # args[3]
        h_scale,          # args[4]
        h_shift,          # args[5]
        h_output,         # args[6]
        tirx.const(C_in,    "int32"),   # args[7]
        tirx.const(H_in,    "int32"),   # args[8]
        tirx.const(W_in,    "int32"),   # args[9]
        tirx.const(C_out,   "int32"),   # args[10]
        tirx.const(KH,      "int32"),   # args[11]
        tirx.const(KW,      "int32"),   # args[12]
        tirx.const(stride_h,"int32"),   # args[13]  ← was incorrectly used
        tirx.const(stride_w,"int32"),   # args[14]
        tirx.const(pad_top, "int32"),   # args[15]  ← correct guard source
        tirx.const(pad_bottom,"int32"), # args[16]
        tirx.const(pad_left,"int32"),   # args[17]
        tirx.const(pad_right,"int32"),  # args[18]
    )
    body = tirx.Evaluate(call)
    return tirx.PrimFunc(
        [h_input, h_kernel, h_bias, h_scale, h_shift, h_output],
        body,
    )


def _collect_allocate_sizes(func):
    """Return a list of all AllocBuffer extents (as ints) in the PrimFunc body."""
    sizes = []

    def _visit(node):
        for ext in node.buffer.shape:
            if isinstance(ext, tirx.IntImm):
                sizes.append(int(ext.value))

    tvm_ffi.structural_walk(func.body, (tirx.AllocBuffer, _visit), order="post")
    return sizes


_L2_BUDGET = 2 * 1024 * 1024  # 2 MB — large enough to cache both input and weights


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_guard_uses_pad_top_not_stride_h():
    """Guard size must be pad_top * W_in * 1, not stride_h * W_in * 1.

    With stride_h=1 and pad_top=2, the correct guard is 2*W_in=56 bytes.
    The old (broken) code would give 1*W_in=28 (stride_h) or fall back to
    128 bytes — neither equals the expected 56 bytes.
    """
    C_in, H_in, W_in = 64, 28, 28
    C_out, KH, KW = 64, 3, 3
    stride_h = 1   # args[13] — was the source of the wrong guard
    pad_top = 2    # args[15] — the correct source; differs from stride_h

    func = _make_conv2d_primfunc(
        "mmalib_conv2d_i8",
        C_in, H_in, W_in, C_out, KH, KW,
        stride_h, stride_w=1, pad_top=pad_top, pad_bottom=2,
        pad_left=0, pad_right=0,
    )
    mod = tvm.IRModule({"mmalib_conv2d": func})
    mod_after = InjectMMALIBDMA(_L2_BUDGET)(mod)
    sizes = _collect_allocate_sizes(mod_after["mmalib_conv2d"])

    expected_guard = pad_top * W_in  # elem_bytes=1 for int8
    assert expected_guard in sizes, (
        f"Guard not found. Expected {expected_guard} bytes ({pad_top}*{W_in}*1). "
        f"Got allocations: {sorted(sizes)}. "
        f"If stride_h={stride_h} was used instead, guard would be {stride_h * W_in}."
    )


def test_guard_i16_conv2d_with_padding():
    """Guard size for i16 conv2d is pad_top * W_in * 2 (int16 = 2 bytes/elem)."""
    C_in, H_in, W_in = 32, 28, 28
    C_out, KH, KW = 32, 3, 3
    pad_top = 1

    func = _make_conv2d_primfunc(
        "mmalib_conv2d_i16",
        C_in, H_in, W_in, C_out, KH, KW,
        stride_h=1, stride_w=1,
        pad_top=pad_top, pad_bottom=1, pad_left=1, pad_right=1,
    )
    mod = tvm.IRModule({"mmalib_conv2d_i16_fn": func})
    mod_after = InjectMMALIBDMA(_L2_BUDGET)(mod)
    sizes = _collect_allocate_sizes(mod_after["mmalib_conv2d_i16_fn"])

    expected_guard = pad_top * W_in * 2  # elem_bytes=2 for int16
    assert expected_guard in sizes, (
        f"i16 guard not found. Expected {expected_guard} ({pad_top}*{W_in}*2). "
        f"Got allocations: {sorted(sizes)}."
    )


def test_guard_fallback_128_when_no_padding():
    """Guard falls back to 128 bytes when pad_top == 0."""
    func = _make_conv2d_primfunc(
        "mmalib_conv2d_i8",
        64, 28, 28, 64, 3, 3,
        stride_h=1, stride_w=1,
        pad_top=0, pad_bottom=0, pad_left=0, pad_right=0,
    )
    mod = tvm.IRModule({"mmalib_conv2d_nopad": func})
    mod_after = InjectMMALIBDMA(_L2_BUDGET)(mod)
    sizes = _collect_allocate_sizes(mod_after["mmalib_conv2d_nopad"])

    assert 128 in sizes, (
        f"Fallback 128-byte guard not found in allocations: {sorted(sizes)}"
    )


def test_guard_i8_unpadded_stride2():
    """Guard is 128 bytes (fallback) for stride-2 conv with no padding.

    This also verifies stride_h != pad_top does not cause a false-positive guard:
    stride_h=2 > 0 but pad_top=0, so the guard should be 128 not 2*W_in.
    """
    func = _make_conv2d_primfunc(
        "mmalib_conv2d_i8",
        64, 56, 56, 64, 3, 3,
        stride_h=2, stride_w=2,     # stride > 1, but no padding
        pad_top=0, pad_bottom=0, pad_left=0, pad_right=0,
    )
    mod = tvm.IRModule({"mmalib_conv2d_s2": func})
    mod_after = InjectMMALIBDMA(_L2_BUDGET)(mod)
    sizes = _collect_allocate_sizes(mod_after["mmalib_conv2d_s2"])

    # stride_h=2 and W_in=56 → if stride was misread as pad_top, guard=112
    wrong_guard = 2 * 56  # what the old code would compute if stride was used
    assert wrong_guard not in sizes or 128 in sizes, (
        f"Guard appears to be using stride_h ({wrong_guard}) instead of pad_top "
        f"(0→128). Allocations: {sorted(sizes)}"
    )
    assert 128 in sizes, (
        f"Expected 128-byte fallback guard. Got: {sorted(sizes)}"
    )


def _make_dwconv_primfunc(kernel_name, channels, H_in, W_in, KH, KW,
                          stride_h, stride_w, pad_top, pad_bottom, pad_left, pad_right):
    """Build the minimal TIR PrimFunc InjectMMALIBDMA expects for a depthwise call.

    call_extern(kernel_name, input, weight, bias, scale, shift, output,
                channels, H_in, W_in, KH, KW, stride_h, stride_w,
                pad_top, pad_bottom, pad_left, pad_right, num_groups)
    """
    h_input = tirx.Var("input", "handle")
    h_weight = tirx.Var("weight", "handle")
    h_bias = tirx.Var("bias", "handle")
    h_scale = tirx.Var("scale", "handle")
    h_shift = tirx.Var("shift", "handle")
    h_output = tirx.Var("output", "handle")

    call = tirx.call_extern(
        "int32",
        kernel_name,
        h_input,
        h_weight,
        h_bias,
        h_scale,
        h_shift,
        h_output,
        tirx.const(channels, "int32"),   # args[7]
        tirx.const(H_in, "int32"),       # args[8]
        tirx.const(W_in, "int32"),       # args[9]
        tirx.const(KH, "int32"),         # args[10]
        tirx.const(KW, "int32"),         # args[11]
        tirx.const(stride_h, "int32"),   # args[12]
        tirx.const(stride_w, "int32"),   # args[13]
        tirx.const(pad_top, "int32"),    # args[14]
        tirx.const(pad_bottom, "int32"), # args[15]
        tirx.const(pad_left, "int32"),   # args[16]
        tirx.const(pad_right, "int32"),  # args[17]
        tirx.const(channels, "int32"),   # args[18] num_groups (== channels, true depthwise)
    )
    body = tirx.Evaluate(call)
    return tirx.PrimFunc([h_input, h_weight, h_bias, h_scale, h_shift, h_output], body)


def test_dwconv_i8_weight_bytes_uses_groups_not_channels_squared():
    """Depthwise weight tensor is [channels, 1, KH, KW], not [channels, channels, KH, KW].

    Before the fix, _extract_dims_dwconv2d_i8 set c_in=channels with no
    `groups`, so weight_bytes = channels * channels * KH * KW -- quadratic
    in channels instead of linear, over-reading past the real weight
    buffer by a factor of `channels`. For channels=128, KH=KW=3: the wrong
    size is 147456 bytes vs. the correct 1152 (128*1*3*3).
    """
    channels, H_in, W_in, KH, KW = 128, 8, 8, 3, 3
    func = _make_dwconv_primfunc(
        "mmalib_depthwise_conv2d_i8", channels, H_in, W_in, KH, KW,
        stride_h=1, stride_w=1, pad_top=1, pad_bottom=1, pad_left=1, pad_right=1,
    )
    mod = tvm.IRModule({"mmalib_dwconv2d": func})
    mod_after = InjectMMALIBDMA(_L2_BUDGET)(mod)
    sizes = _collect_allocate_sizes(mod_after["mmalib_dwconv2d"])

    correct_weight_bytes = channels * 1 * KH * KW
    wrong_weight_bytes = channels * channels * KH * KW
    assert correct_weight_bytes in sizes, (
        f"Correct weight size {correct_weight_bytes} (channels*1*KH*KW) not found. "
        f"Got allocations: {sorted(sizes)}."
    )
    assert wrong_weight_bytes not in sizes, (
        f"Found the quadratic-in-channels wrong weight size {wrong_weight_bytes} "
        f"(channels*channels*KH*KW) -- the groups fix regressed. "
        f"Allocations: {sorted(sizes)}."
    )


def test_dwconv_i16_weight_bytes_uses_groups_not_channels_squared():
    """Same bug/fix as the i8 test, for mmalib_depthwise_conv2d_i16 (elem_bytes=2)."""
    channels, H_in, W_in, KH, KW = 96, 14, 14, 3, 3
    func = _make_dwconv_primfunc(
        "mmalib_depthwise_conv2d_i16", channels, H_in, W_in, KH, KW,
        stride_h=1, stride_w=1, pad_top=1, pad_bottom=1, pad_left=1, pad_right=1,
    )
    mod = tvm.IRModule({"mmalib_dwconv2d_i16_fn": func})
    mod_after = InjectMMALIBDMA(_L2_BUDGET)(mod)
    sizes = _collect_allocate_sizes(mod_after["mmalib_dwconv2d_i16_fn"])

    correct_weight_bytes = channels * 1 * KH * KW * 2
    wrong_weight_bytes = channels * channels * KH * KW * 2
    assert correct_weight_bytes in sizes, (
        f"Correct weight size {correct_weight_bytes} not found. "
        f"Got allocations: {sorted(sizes)}."
    )
    assert wrong_weight_bytes not in sizes, (
        f"Found the quadratic-in-channels wrong weight size {wrong_weight_bytes}. "
        f"Allocations: {sorted(sizes)}."
    )


def _l2_rounded(nbytes):
    return (nbytes + 127) // 128 * 128


def test_l2_plan_fits_budget_with_guard():
    """Every L2 plan the pass picks must fit the budget as the bump allocator
    lays it out: the guard buffer (pad_top * W_in bytes) plus each buffer
    rounded up to 128 bytes. The pass used to size only input + weights, so
    a heavily padded, wide input could pick a plan that overflowed L2 and
    fell back to DDR at run time."""
    C_in, H_in, W_in, C_out, KH, KW = 64, 30, 2000, 64, 7, 7
    pad = 3  # guard = 3 * 2000 = 6000 bytes
    input_bytes = C_in * H_in * W_in
    weight_bytes = C_out * C_in * KH * KW
    # Room for input + weights, but not for the guard on top.
    budget = input_bytes + weight_bytes + 1024

    func = _make_conv2d_primfunc(
        "mmalib_conv2d_i8", C_in, H_in, W_in, C_out, KH, KW,
        1, 1, pad, pad, pad, pad,
    )
    mod_after = InjectMMALIBDMA(budget)(tvm.IRModule({"mmalib_conv2d": func}))
    sizes = _collect_allocate_sizes(mod_after["mmalib_conv2d"])

    assert sizes, "the input still fits with its guard, so it must be staged"
    assert sum(_l2_rounded(n) for n in sizes) <= budget, (
        f"L2 plan {sizes} exceeds the {budget}-byte budget"
    )
    assert weight_bytes not in sizes, "whole weights no longer fit beside the guard"


def test_input_skipped_when_only_the_guard_overflows():
    """An input that fits L2 alone but not with its guard must not be
    staged at all."""
    C_in, H_in, W_in, C_out, KH, KW = 16, 16, 2048, 16, 3, 3
    pad = 2  # guard = 2 * 2048 = 4096 bytes
    input_bytes = C_in * H_in * W_in
    func = _make_conv2d_primfunc(
        "mmalib_conv2d_i8", C_in, H_in, W_in, C_out, KH, KW,
        1, 1, pad, pad, 0, 0,
    )
    mod_after = InjectMMALIBDMA(input_bytes + 1024)(tvm.IRModule({"mmalib_conv2d": func}))
    assert _collect_allocate_sizes(mod_after["mmalib_conv2d"]) == []
