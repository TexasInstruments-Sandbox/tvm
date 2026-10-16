"""Toolchain-free tests for tvm.contrib.c7x.compile.compile_model.

The heavy steps (relax.build, cmake, TIDL) are replaced with stubs, so these
only check argument handling, target strings and the per-target control flow.
"""

import json

import pytest

pytestmark = [pytest.mark.quick]

compile_mod = pytest.importorskip("tvm.contrib.c7x.compile")


class _FakeMod:
    """Stand-in IRModule whose ``main`` has the given runtime input names."""

    def __init__(self, names):
        import types

        self._main = types.SimpleNamespace(
            params=[types.SimpleNamespace(name=n) for n in names]
        )

    def __getitem__(self, key):
        return self._main


def _compile(artifacts_dir, device="evm", board="j722s", options=None, **kw):
    """Call compile_model with every required argument filled in."""
    if "mod" not in kw:
        kw.setdefault("model_path", "m.onnx")
        kw.setdefault("input_shape_dict", {})
    return compile_mod.compile_model(
        platform=board,
        compile_for_device=device,
        compile_options={} if options is None else options,
        artifacts_dir=artifacts_dir,
        **kw,
    )


def _save_onnx(model, tmp_path, name="m.onnx"):
    """Write a loaded ONNX model to disk; compile_model takes a path."""
    import onnx

    path = tmp_path / name
    onnx.save(model, str(path))
    return path


@pytest.mark.parametrize("board", ["j722s", "beagley-ai", "am62d"])
def test_check_board(board):
    assert compile_mod._check_board(board) == board


@pytest.mark.parametrize("board", ["am99", "j722s-evm", "evm", "beagley", "J722S", None])
def test_check_board_unknown(board):
    with pytest.raises(ValueError, match="Unknown board"):
        compile_mod._check_board(board)


@pytest.mark.parametrize(
    "target,board,expected_flags,absent_flags",
    [
        ("c7x_dload", "j722s", ["-mmalib=1"], ["-tidl-kernels=0", "-l2-sram-size"]),
        ("c7x_dload", "beagley-ai", ["-tidl-kernels=0", "-mmalib=1"], ["-l2-sram-size"]),
        ("c7x_dload", "am62d", ["-mmalib=1", "-l2-sram-size=245760"], ["-tidl-kernels=0"]),
        ("c7x_host", "beagley-ai", ["-mmalib=1"], ["-tidl-kernels=0"]),
        ("c7x_host", "am62d", ["-l2-sram-size=245760"], ["-tidl-kernels=0"]),
    ],
)
def test_make_target_string(target, board, expected_flags, absent_flags):
    s = compile_mod.make_target_string(target, board)
    assert s.startswith("c_static_lib -mcpu=c7x")
    for f in expected_flags:
        assert f in s
    for f in absent_flags:
        assert f not in s


def test_make_target_string_options():
    s = compile_mod.make_target_string(
        "c7x_dload", "j722s", mmalib=False, profile_layers=True, tidl_runtime=True
    )
    assert "-mmalib=1" not in s
    assert "-profile-layers" in s and "-tidl-runtime=1" in s


def test_make_target_string_tidl_kernels_override():
    s = compile_mod.make_target_string("c7x_dload", "am62d", tidl_kernels=False)
    assert "-tidl-kernels=0" in s
    assert "-tidl-kernels=0" not in compile_mod.make_target_string(
        "c7x_dload", "beagley-ai", tidl_kernels=True
    )
    assert "-tidl-kernels=0" not in compile_mod.make_target_string(
        "c7x_host", "j722s", tidl_kernels=False
    )


def test_make_target_string_bad_target():
    with pytest.raises(ValueError):
        compile_mod.make_target_string("x86", "j722s")


@pytest.fixture
def stubbed(tmp_path, monkeypatch):
    """Stub out the toolchain and record what compile_model asks for."""
    calls = {"c_sources": [], "host": 0, "dynmod": 0, "inputs": ["x"], "order": []}
    monkeypatch.setattr(compile_mod, "check_environment", lambda: None)
    # No firmware manifest unless a test passes one, whatever is on this host.
    from tvm.data.ti_dsp import paths

    monkeypatch.delenv(paths.FIRMWARE_MANIFEST_ENV, raising=False)
    monkeypatch.setattr(paths, "find_firmware_manifests", lambda board=None: [])
    monkeypatch.setattr(
        compile_mod, "_load_module",
        lambda *a, **k: _FakeMod(calls["inputs"]),
    )

    def fake_sources(mod, target_string, output_dir, relax_pipeline=None):
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "weights.bin").write_bytes(b"w")
        calls["c_sources"].append(target_string)
        return output_dir

    def fake_host(gen_dir, build_dir, **kw):
        calls["order"].append("host")
        calls["host"] += 1
        if calls.get("fail_host"):
            raise RuntimeError("host boom")
        build_dir.mkdir(parents=True, exist_ok=True)
        exe = build_dir / "cg_dsp"
        exe.write_bytes(b"x")
        exe.chmod(0o755)
        return exe

    def fake_dynmod(gen_dir, build_dir, **kw):
        calls["order"].append("dynmod")
        calls["dynmod"] += 1
        build_dir.mkdir(parents=True, exist_ok=True)
        out = build_dir / "lib0.out"
        out.write_bytes(b"x")
        return out

    monkeypatch.setattr(compile_mod, "build_c_sources", fake_sources)
    monkeypatch.setattr(compile_mod, "build_c7x_host", fake_host)
    monkeypatch.setattr(compile_mod, "build_dynmod", fake_dynmod)
    return calls


def test_single_target_layout(tmp_path, stubbed):
    assert _compile(tmp_path, "evm") is True
    assert (tmp_path / "lib0.out.c7x_dload").exists()
    assert (tmp_path / "build_c7x_dload" / "lib0.out").exists()
    assert (tmp_path / "generated_c7x_dload").is_dir()
    assert not (tmp_path / "cg_dsp.c7x_host").exists()
    assert stubbed["host"] == 0 and stubbed["dynmod"] == 1


def test_both_targets_build_each_once(tmp_path, stubbed):
    assert _compile(tmp_path, ["pc", "evm"]) is True
    assert (tmp_path / "cg_dsp.c7x_host").exists()
    assert (tmp_path / "lib0.out.c7x_dload").exists()
    assert stubbed["host"] == 1 and stubbed["dynmod"] == 1
    assert len(stubbed["c_sources"]) == 2


def test_both_targets_one_failure_is_reported(tmp_path, stubbed, capsys):
    """The other device still builds, the failure is printed, and the call returns False."""
    stubbed["fail_host"] = True
    assert _compile(tmp_path, "pc,evm") is False
    assert (tmp_path / "lib0.out.c7x_dload").exists()
    assert not (tmp_path / "cg_dsp.c7x_host").exists()
    out = capsys.readouterr().out
    assert "Build failed for c7x_host: RuntimeError: host boom" in out
    assert "built=['evm'] failed=['pc']" in out


def test_all_targets_failing_returns_false(tmp_path, stubbed, capsys):
    """Like neo-tvm, a failed build is a False return, not an exception."""
    stubbed["fail_host"] = True
    assert _compile(tmp_path, "pc") is False
    assert not (tmp_path / "cg_dsp.c7x_host").exists()
    assert "built=[] failed=['pc']" in capsys.readouterr().out


def test_successful_build_returns_true_and_reports_devices(tmp_path, stubbed, capsys):
    assert _compile(tmp_path, "evm,pc") is True
    assert "built=['evm', 'pc'] failed=[]" in capsys.readouterr().out


def test_keep_generated_false_removes_sources(tmp_path, stubbed):
    _compile(tmp_path, "evm", keep_generated=False)
    assert not (tmp_path / "generated_c7x_dload").exists()


def test_mmalib_and_tidl_kernels_default_off(tmp_path, stubbed):
    for board in ("j722s", "beagley-ai", "am62d"):
        _compile(tmp_path / board, "evm", board=board)
    assert all("-mmalib=1" not in s for s in stubbed["c_sources"])
    assert all("-tidl-kernels=0" in s for s in stubbed["c_sources"])


def _manifest(tmp_path, **kw):
    fields = {"schema_version": 1, "board": "am62d", "tidl": True, "tidl_kernels": True,
              "mmalib": True, "firmware": "c7x_compute.out"}
    fields.update(kw)
    fw_dir = tmp_path / "fw"
    fw_dir.mkdir(exist_ok=True)
    (fw_dir / "manifest.json").write_text(json.dumps(fields))
    return fw_dir


def test_manifest_does_not_supply_defaults(tmp_path, stubbed):
    """Unset options stay off even when the manifest says the firmware has them."""
    fw = _manifest(tmp_path, board="am62d", tidl_kernels=True, mmalib=True)
    assert _compile(tmp_path / "o", "evm", board="am62d", firmware_manifest=fw) is True
    (s,) = stubbed["c_sources"]
    assert "-tidl-kernels=0" in s and "-mmalib=1" not in s


def test_tidl_kernels_on_when_requested(tmp_path, stubbed):
    fw = _manifest(tmp_path, board="beagley-ai")
    _compile(
        tmp_path / "o", "evm", board="beagley-ai", firmware_manifest=fw / "manifest.json",
        options={"tidl_kernels": True, "mmalib": True},
    )
    assert "-tidl-kernels=0" not in stubbed["c_sources"][0]
    assert "-mmalib=1" in stubbed["c_sources"][0]


@pytest.mark.parametrize(
    "manifest_kw,call_kw,match",
    [
        ({"board": "j722s"}, {}, "built for board 'j722s'"),
        ({"mmalib": False}, {"compile_options": {"mmalib": True}}, "mmalib=True"),
        ({"tidl_kernels": False}, {"compile_options": {"tidl_kernels": True}}, "tidl_kernels=True"),
        (
            {"tidl": False},
            {"compile_options": {"tidl": True}, "calibration_input_list": [{"x": 0}]},
            "tidl=True",
        ),
    ],
)
def test_manifest_mismatch_warns(
    tmp_path, stubbed, monkeypatch, capsys, manifest_kw, call_kw, match
):
    """A mismatch is a warning; the build runs with the options as given."""
    if call_kw["compile_options"].get("tidl") if "compile_options" in call_kw else False:
        import sys
        import types

        class FakeCompiler:
            def __init__(self, config):
                pass

            def compile(self, mod, params=None):
                return mod, {}

            @staticmethod
            def generate_bridge(mod, path, **kw):
                pass

        fake = types.SimpleNamespace(
            TIDLOffloadCompiler=FakeCompiler, generate_artifacts_c=lambda *a: None
        )
        monkeypatch.setitem(sys.modules, "tvm.relax.backend.tidl", fake)
    fw = _manifest(tmp_path, **manifest_kw)
    extra = {k: v for k, v in call_kw.items() if k != "compile_options"}
    ok = _compile(
        tmp_path / "o", "evm", board="am62d", options=call_kw.get("compile_options"),
        firmware_manifest=fw, **extra,
    )
    out = capsys.readouterr().out
    assert "WARNING" in out and match in out
    assert ok is True
    assert (tmp_path / "o" / "lib0.out.c7x_dload").exists()
    (s,) = stubbed["c_sources"]
    if "mmalib" in call_kw.get("compile_options", {}):
        assert "-mmalib=1" in s
    if "tidl_kernels" in call_kw.get("compile_options", {}):
        assert "-tidl-kernels=0" not in s


def test_manifest_match_no_warning(tmp_path, stubbed, capsys):
    fw = _manifest(tmp_path)
    _compile(tmp_path / "o", "evm", board="am62d", firmware_manifest=fw)
    assert "WARNING" not in capsys.readouterr().out


def test_several_source_manifests_warn(tmp_path, stubbed, monkeypatch, capsys):
    import os

    from tvm.data.ti_dsp import paths

    old, new = tmp_path / "old" / "manifest.json", tmp_path / "new" / "manifest.json"
    for p in (old, new):
        p.parent.mkdir()
        p.write_text(json.dumps({"board": "am62d", "tidl_kernels": p is old}))
    os.utime(old, (1, 1))
    monkeypatch.setattr(paths, "find_firmware_manifests", lambda board=None: [old, new])
    _compile(tmp_path / "o", "evm", board="am62d")
    out = capsys.readouterr().out
    assert "WARNING: several firmware builds" in out
    assert str(new) in out


def test_manifest_not_checked_for_host(tmp_path, stubbed):
    fw = _manifest(tmp_path, board="j722s")
    _compile(tmp_path / "o", "pc", board="am62d", firmware_manifest=fw)


def test_manifest_from_env(tmp_path, monkeypatch):
    from tvm.data.ti_dsp import paths

    fw = _manifest(tmp_path, board="j722s")
    monkeypatch.setenv(paths.FIRMWARE_MANIFEST_ENV, str(fw))
    assert paths.find_firmware_manifests("am62d") == [fw / "manifest.json"]
    monkeypatch.setenv(paths.FIRMWARE_MANIFEST_ENV, str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError):
        paths.find_firmware_manifests("am62d")


def test_manifest_from_source_tree(tmp_path, monkeypatch):
    from tvm.data.ti_dsp import paths

    monkeypatch.delenv(paths.FIRMWARE_MANIFEST_ENV, raising=False)
    monkeypatch.setattr(paths, "_DATA_DIR", tmp_path / "python" / "tvm" / "data" / "ti_dsp")
    monkeypatch.setenv("TVM_HOME", str(tmp_path))
    dsp = tmp_path / "src" / "runtime" / "ti_dsp" / "firmware" / "c7x" / "dsp"
    for name, board in [("build-am62d", "am62d"), ("build-am62d-tidl-OFF-mmalib-ON", "am62d"),
                        ("build-j722s-4GB", "j722s")]:
        (dsp / name).mkdir(parents=True)
        (dsp / name / "manifest.json").write_text(json.dumps({"board": board}))
    assert [p.parent.name for p in paths.find_firmware_manifests("am62d")] == [
        "build-am62d", "build-am62d-tidl-OFF-mmalib-ON"
    ]
    assert [p.parent.name for p in paths.find_firmware_manifests("j722s")] == ["build-j722s-4GB"]
    assert paths.find_firmware_manifests("beagley-ai") == []


def test_tidl_requires_calibration_inputs(tmp_path, stubbed):
    with pytest.raises(ValueError, match="calibration_input_list"):
        _compile(tmp_path, options={"tidl": True})


@pytest.mark.parametrize("device", ["c66x", "pc,x86", ["evm", "c7x_host"]])
def test_bad_compile_for_device(tmp_path, stubbed, device):
    with pytest.raises(ValueError, match="Unknown compile_for_device"):
        _compile(tmp_path, device)


@pytest.mark.parametrize("device", ["", [], ",", "pc,"])
def test_empty_compile_for_device(tmp_path, stubbed, device):
    with pytest.raises(ValueError, match="at least one"):
        _compile(tmp_path, device)


@pytest.mark.parametrize(
    "device,expected",
    [
        ("pc", ["c7x_host"]),
        ("evm", ["c7x_dload"]),
        ("pc,evm", ["c7x_host", "c7x_dload"]),
        (" evm , pc ", ["c7x_dload", "c7x_host"]),
        (["pc", "evm"], ["c7x_host", "c7x_dload"]),
        (("evm",), ["c7x_dload"]),
        (["pc", "pc"], ["c7x_host"]),
    ],
)
def test_parse_compile_for_device(device, expected):
    assert compile_mod._parse_compile_for_device(device) == expected


def test_devices_build_in_the_order_requested(tmp_path, stubbed):
    _compile(tmp_path, "evm,pc")
    # c7x_dload gets -tidl-kernels=0 (default off); c7x_host never does.
    assert ["-tidl-kernels=0" in s for s in stubbed["c_sources"]] == [True, False]
    assert stubbed["order"] == ["dynmod", "host"]


@pytest.mark.parametrize(
    "missing",
    [
        "platform", "compile_for_device", "compile_options",
        "artifacts_dir",
    ],
)
def test_required_arguments(tmp_path, stubbed, missing):
    kw = dict(
        platform="j722s", compile_for_device="evm", compile_options={},
        artifacts_dir=tmp_path, model_path="m.onnx", input_shape_dict={},
    )
    del kw[missing]
    with pytest.raises(TypeError, match=missing):
        compile_mod.compile_model(**kw)


def test_arguments_are_keyword_only():
    with pytest.raises(TypeError):
        compile_mod.compile_model("j722s", "evm", {}, "out", None, "m.onnx", {})


@pytest.fixture
def fake_tidl(monkeypatch):
    """Replace TIDLOffloadCompiler and record the config it is given."""
    import sys
    import types

    seen = {}

    class FakeCompiler:
        def __init__(self, config):
            seen["config"] = config

        def compile(self, mod, params=None):
            return mod, {}

        @staticmethod
        def generate_bridge(mod, path, **kw):
            pass

    fake = types.SimpleNamespace(
        TIDLOffloadCompiler=FakeCompiler, generate_artifacts_c=lambda *a: None
    )
    monkeypatch.setitem(sys.modules, "tvm.relax.backend.tidl", fake)
    return seen


def test_compile_options_set_arguments(tmp_path, stubbed):
    _compile(tmp_path, "evm", board="beagley-ai", options={"mmalib": False, "profile_layers": True})
    (s,) = stubbed["c_sources"]
    assert "-mmalib=1" not in s and "-tidl-kernels=0" in s and "-profile-layers" in s


def test_board_in_compile_options_rejected(tmp_path, stubbed):
    with pytest.raises(ValueError, match="board"):
        _compile(tmp_path, "pc", options={"board": "j722s"})


def test_compile_options_go_to_tidl(tmp_path, stubbed, fake_tidl):
    _compile(
        tmp_path, "pc", board="am62d",
        options={
            "tidl": True, "mmalib": True, "tidl_kernels": True,
            "advanced_options:calibration_frames": 3,
            "advanced_options:calibration_iterations": 2,
        },
        calibration_input_list=[{"x": "f0"}],
    )
    cfg = fake_tidl["config"]
    assert cfg["tidl_options"] == {
        "advanced_options:calibration_frames": 3,
        "advanced_options:calibration_iterations": 2,
    }
    assert cfg["calibration_inputs"] == ["f0", "f0", "f0"]
    assert cfg["num_calibration_frames"] == 3


def test_compile_options_tidl_off_ignores_calibration(tmp_path, stubbed, fake_tidl):
    _compile(
        tmp_path, "pc",
        options={"tidl": False, "advanced_options:calibration_frames": 5},
        calibration_input_list=[{"x": "f0"}, {"x": "f1"}],
    )
    assert "config" not in fake_tidl


def test_tidl_tools_path_auto_detects_by_default(tmp_path, stubbed, fake_tidl):
    _compile(tmp_path, "pc", options={"tidl": True}, calibration_input_list=[{"x": "f0"}])
    assert "tidl_tools_dir" not in fake_tidl["config"]


def test_tidl_tools_path_option_reaches_tidl(tmp_path, stubbed, fake_tidl):
    _compile(
        tmp_path, "pc",
        options={"tidl": True, "tidl_tools_path": "/x/tidl", "tensor_bits": 8},
        calibration_input_list=[{"x": "f0"}],
    )
    cfg = fake_tidl["config"]
    assert cfg["tidl_tools_dir"] == "/x/tidl"
    # A build setting, not a TIDL import option.
    assert cfg["tidl_options"] == {"tensor_bits": 8}


@pytest.mark.parametrize(
    "frames,n,match",
    [([{"x": "a"}, {"x": "b"}], 3, "only 2"), ([{"x": "a"}], 0, "positive")],
)
def test_bad_calibration_frames(tmp_path, stubbed, fake_tidl, frames, n, match):
    with pytest.raises(ValueError, match=match):
        _compile(
            tmp_path, "pc",
            options={"tidl": True, "advanced_options:calibration_frames": n},
            calibration_input_list=frames,
        )


def _two_input_onnx():
    """y = (a @ W) + b: runtime inputs a and b, one weight W (4x3)."""
    np = pytest.importorskip("numpy")
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    w = numpy_helper.from_array(np.arange(12, dtype="float32").reshape(4, 3), "W")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["a", "W"], ["m"]), helper.make_node("Add", ["m", "b"], ["y"])],
        "two_input",
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 3]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])],
        initializer=[w],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    return onnx, model


def test_load_module_requires_shapes_for_every_input(tmp_path):
    _, model = _two_input_onnx()
    with pytest.raises(ValueError, match=r"must give a shape for every model input \['a', 'b'\]"):
        compile_mod._load_module(_save_onnx(model, tmp_path), {})


def test_load_module_rejects_missing_input_shape(tmp_path):
    _, model = _two_input_onnx()
    with pytest.raises(ValueError, match=r"missing a shape for model input\(s\) \['b'\]"):
        compile_mod._load_module(_save_onnx(model, tmp_path), {"a": [1, 4]})


def test_load_module_rejects_unknown_input_shape_name(tmp_path):
    """from_onnx would silently ignore a typo, so it is rejected here."""
    _, model = _two_input_onnx()
    with pytest.raises(ValueError, match=r"names \['zz'\], which are not inputs"):
        compile_mod._load_module(_save_onnx(model, tmp_path), {"a": [1, 4], "b": [1, 3], "zz": [1]})


def test_load_module_shape_check_ignores_initializer_inputs(tmp_path):
    """An older export that also lists the weight as a graph input needs no shape for it."""
    onnx, model = _two_input_onnx()
    weight_input = onnx.helper.make_tensor_value_info("W", onnx.TensorProto.FLOAT, [4, 3])
    model.graph.input.append(weight_input)
    mod = compile_mod._load_module(_save_onnx(model, tmp_path), {"a": [1, 4], "b": [1, 3]})
    assert [p.name for p in mod["main"].params] == ["a", "b"]


def test_relax_module_ignores_input_shape_dict():
    import numpy as np

    import tvm
    from tvm import relax

    mod, named = _unbound_relax_module()
    weights = {n: tvm.runtime.tensor(np.zeros(p.shape, "float32")) for n, p in named}
    bound = relax.transform.BindParams("main", weights)(mod)
    assert compile_mod._load_module(None, {}, bound) is bound
    assert compile_mod._load_module(None, {"unrelated": [1]}, bound) is bound


def test_load_module_multi_input_keeps_both_inputs(tmp_path):
    _, model = _two_input_onnx()
    mod = compile_mod._load_module(_save_onnx(model, tmp_path), {"a": [1, 4], "b": [1, 3]})
    # The weight W is a bound constant, so only the two runtime inputs remain.
    assert [p.name for p in mod["main"].params] == ["a", "b"]


def _unbound_relax_module():
    """A module whose ``main`` takes the weight ``conv.weight`` as a second param."""
    pytest.importorskip("numpy")
    from tvm.relax.frontend import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2D(3, 8, 3, padding=1, bias=False)

        def forward(self, x):
            return nn.relu(self.conv(x))

    import tvm

    mod, named = Net().export_tvm(spec={"forward": {"x": nn.spec.Tensor((1, 3, 8, 8), "float32")}})
    mod = tvm.IRModule({"main": mod["forward"].with_attr("global_symbol", "main")})
    return mod, named


def test_relax_module_with_unbound_weights_is_rejected():
    mod, _ = _unbound_relax_module()
    assert [p.name for p in mod["main"].params] == ["x", "conv.weight"]
    with pytest.raises(ValueError, match=r"beyond its 1 runtime input\(s\): \['conv.weight'\]"):
        compile_mod._load_module(None, {}, mod)


def test_relax_module_with_bound_weights_is_accepted():
    import numpy as np

    import tvm
    from tvm import relax

    mod, named = _unbound_relax_module()
    weights = {n: tvm.runtime.tensor(np.zeros(p.shape, "float32")) for n, p in named}
    bound = relax.transform.BindParams("main", weights)(mod)
    assert compile_mod._load_module(None, {}, bound) is bound
    assert [p.name for p in bound["main"].params] == ["x"]


def test_relax_module_needs_main():
    from tvm.relax.frontend import nn

    class Net(nn.Module):
        def forward(self, x):
            return nn.relu(x)

    mod, _ = Net().export_tvm(spec={"forward": {"x": nn.spec.Tensor((1, 4), "float32")}})
    assert "main" not in [g.name_hint for g in mod.get_global_vars()]
    with pytest.raises(ValueError, match="no function named 'main'"):
        compile_mod._load_module(None, {}, mod)


def test_onnx_model_passes_the_bound_weights_check(tmp_path):
    """An ONNX import has no ``params`` beyond its inputs, so the check is a no-op."""
    _, model = _two_input_onnx()
    mod = compile_mod._load_module(_save_onnx(model, tmp_path), {"a": [1, 4], "b": [1, 3]})
    compile_mod._check_params_bound(mod)


def test_params_bind_unbound_weights():
    import numpy as np

    mod, named = _unbound_relax_module()
    params = {n: np.zeros([int(d) for d in p.shape], "float32") for n, p in named}
    bound = compile_mod._load_module(None, {}, mod, params)
    assert [p.name for p in bound["main"].params] == ["x"]


def test_params_unknown_name_is_rejected():
    mod, _ = _unbound_relax_module()
    with pytest.raises(ValueError, match=r"names \['nope'\], which are not parameters"):
        compile_mod._load_module(None, {}, mod, {"nope": 1})


def test_params_partial_still_reports_unbound_weights():
    mod, _ = _unbound_relax_module()
    with pytest.raises(ValueError, match=r"conv\.weight"):
        compile_mod._load_module(None, {}, mod, {})


def test_compile_model_accepts_mod_with_params(tmp_path, stubbed):
    import numpy as np

    mod, named = _unbound_relax_module()
    params = {n: np.zeros([int(d) for d in p.shape], "float32") for n, p in named}
    # _load_module is stubbed by `stubbed`; only the argument pairing is exercised.
    assert _compile(tmp_path, "pc", mod=mod, params=params) is True


def test_neither_model_path_nor_mod_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Pass either model_path"):
        _compile(tmp_path, "pc", model_path=None, input_shape_dict={})


def test_model_path_and_mod_together_is_rejected(tmp_path):
    mod, _ = _unbound_relax_module()
    with pytest.raises(ValueError, match="not both"):
        _compile(tmp_path, "pc", model_path="m.onnx", mod=mod)


def test_params_with_model_path_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="params only applies to mod"):
        _compile(tmp_path, "pc", params={"w": 1})


def test_mod_must_be_an_irmodule(tmp_path):
    with pytest.raises(ValueError, match=r"mod must be a tvm\.IRModule"):
        _compile(tmp_path, "pc", mod="m.onnx")


def test_model_path_must_be_a_path(tmp_path):
    with pytest.raises(ValueError, match="model_path must be the path"):
        _compile(tmp_path, "pc", model_path=object())


def test_compile_model_rejects_unbound_relax_module(tmp_path, monkeypatch):
    """compile_model fails early, before the toolchain or any build step runs."""
    monkeypatch.setattr(compile_mod, "check_environment", lambda: None)
    mod, _ = _unbound_relax_module()
    with pytest.raises(ValueError, match=r"conv\.weight"):
        _compile(tmp_path, "pc", mod=mod)
    assert not (tmp_path / "generated_c7x_host").exists()


def test_single_input_frames_are_unwrapped(tmp_path, stubbed, fake_tidl):
    """A one-input model gets one array per frame, as the TIDL backend expects."""
    _compile(
        tmp_path, "pc", options={"tidl": True},
        calibration_input_list=[{"x": "f0"}, {"x": "f1"}],
    )
    assert fake_tidl["config"]["calibration_inputs"] == ["f0", "f1"]


def test_single_dict_is_one_frame(tmp_path, stubbed, fake_tidl):
    _compile(tmp_path, "pc", options={"tidl": True}, calibration_input_list={"x": "f0"})
    cfg = fake_tidl["config"]
    assert cfg["num_calibration_frames"] == 1 and cfg["calibration_inputs"] == ["f0"]


def test_multi_input_frames_are_matched_by_name(tmp_path, stubbed, fake_tidl):
    """Dict key order does not matter; arrays reach the backend in input order."""
    stubbed["inputs"] = ["a", "b"]
    frames = [{"b": "b0", "a": "a0"}, {"a": "a1", "b": "b1"}]
    _compile(tmp_path, "pc", options={"tidl": True}, calibration_input_list=frames)
    cfg = fake_tidl["config"]
    assert cfg["num_calibration_frames"] == 2
    assert cfg["calibration_inputs"] == [["a0", "b0"], ["a1", "b1"]]


def test_calibration_frame_accepts_tvm_tensors(tmp_path, stubbed, fake_tidl):
    class Tensor:
        def numpy(self):
            return "as-numpy"

    _compile(tmp_path, "pc", options={"tidl": True}, calibration_input_list=[{"x": Tensor()}])
    assert fake_tidl["config"]["calibration_inputs"] == ["as-numpy"]


def test_calibration_unknown_input_name_rejected(tmp_path, stubbed, fake_tidl):
    with pytest.raises(ValueError, match="input name, nope, is not found"):
        _compile(
            tmp_path, "pc", options={"tidl": True},
            calibration_input_list=[{"x": "f0", "nope": "f1"}],
        )
    assert "config" not in fake_tidl


def test_calibration_missing_input_rejected(tmp_path, stubbed, fake_tidl):
    stubbed["inputs"] = ["a", "b"]
    with pytest.raises(ValueError, match=r"frame 1 is missing inputs \['b'\]"):
        _compile(
            tmp_path, "pc", options={"tidl": True},
            calibration_input_list=[{"a": 1, "b": 2}, {"a": 3}],
        )


@pytest.mark.parametrize("frame", ["f0", [1, 2], 5])
def test_calibration_frame_must_be_a_dict(tmp_path, stubbed, fake_tidl, frame):
    with pytest.raises(ValueError, match=r"one \{input_name: array\} dict per frame"):
        _compile(tmp_path, "pc", options={"tidl": True}, calibration_input_list=[frame])


def test_runtime_input_names_are_main_params():
    assert compile_mod._runtime_input_names(_FakeMod(["a", "b"])) == ["a", "b"]


# ---------------------------------------------------------------------------
# Real TIDL import (no stubs for load / partition / import / calibrate)
# ---------------------------------------------------------------------------


def _tidl_tools_path():
    """The TIDL tools directory to import with, or skip when it is not staged."""
    from tvm.relax.backend.tidl import tools

    try:
        tools.tidl_tools_dir({}, need="import")
    except FileNotFoundError:
        pytest.skip("TIDL tools directory not staged (partition needs the .so)")
    return None  # None = auto-detect (the copy packaged in tvm)


def _two_input_conv_onnx():
    """y = relu(conv(a)) + relu(conv(b)); a has 3 channels, b has 4.

    The different channel counts mean calibration frames bound to the wrong
    input (e.g. by dict order instead of by name) fail instead of passing.
    """
    np = pytest.importorskip("numpy")
    pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    inits, nodes = [], []
    for inp, cin in (("a", 3), ("b", 4)):
        w = rng.standard_normal((8, cin, 3, 3)).astype("float32") * 0.1
        inits.append(numpy_helper.from_array(w, f"{inp}_w"))
        nodes += [
            helper.make_node("Conv", [inp, f"{inp}_w"], [f"{inp}_c"], pads=[1, 1, 1, 1]),
            helper.make_node("Relu", [f"{inp}_c"], [f"{inp}_r"]),
        ]
    nodes.append(helper.make_node("Add", ["a_r", "b_r"], ["y"]))
    graph = helper.make_graph(
        nodes,
        "two_input_conv",
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 3, 32, 32]),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 4, 32, 32]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, 32, 32])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    return model


@pytest.fixture
def real_tidl(monkeypatch):
    """Real load, partition, TIDL import and calibration; only the native build is stubbed.

    The TI C7x compiler is not needed to check the TIDL import, so the
    environment check and the final link are replaced.
    """
    from tvm.data.ti_dsp import paths

    monkeypatch.setattr(compile_mod, "check_environment", lambda: None)
    monkeypatch.delenv(paths.FIRMWARE_MANIFEST_ENV, raising=False)
    monkeypatch.setattr(paths, "find_firmware_manifests", lambda board=None: [])

    def fake_host(gen_dir, build_dir, **kw):
        build_dir.mkdir(parents=True, exist_ok=True)
        exe = build_dir / "cg_dsp"
        exe.write_bytes(b"x")
        return exe

    monkeypatch.setattr(compile_mod, "build_c7x_host", fake_host)
    return _tidl_tools_path()


def test_real_tidl_import_multi_input_by_name(tmp_path, real_tidl):
    """Name-keyed frames, listed in the wrong order, calibrate a two-input model."""
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(1)
    frames = [
        # b before a on purpose: matching is by name, not by dict order.
        {
            "b": rng.standard_normal((1, 4, 32, 32)).astype("float32"),
            "a": rng.standard_normal((1, 3, 32, 32)).astype("float32"),
        }
        for _ in range(2)
    ]
    options = {"tidl": True, "mmalib": True}
    if real_tidl:
        options["tidl_tools_path"] = real_tidl
    ok = _compile(
        tmp_path,
        "pc",
        options=options,
        calibration_input_list=frames,
        model_path=_save_onnx(_two_input_conv_onnx(), tmp_path, "two.onnx"),
        input_shape_dict={"a": [1, 3, 32, 32], "b": [1, 4, 32, 32]},
    )
    assert ok is True
    assert (tmp_path / "cg_dsp.c7x_host").exists()
    # The conv+relu branches were imported by TIDL and produced a network binary.
    assert any((tmp_path / "tidl_artifacts").glob("subgraph*_net.bin"))


def test_real_tidl_import_rejects_unknown_input_name(tmp_path, real_tidl):
    """A frame naming a non-input fails before anything is imported."""
    np = pytest.importorskip("numpy")
    frames = [
        {"a": np.zeros((1, 3, 32, 32), "float32"), "typo": np.zeros((1, 4, 32, 32), "float32")}
    ]
    with pytest.raises(ValueError, match="input name, typo, is not found"):
        _compile(
            tmp_path,
            "pc",
            options={"tidl": True},
            calibration_input_list=frames,
            model_path=_save_onnx(_two_input_conv_onnx(), tmp_path, "two.onnx"),
            input_shape_dict={"a": [1, 3, 32, 32], "b": [1, 4, 32, 32]},
        )
    assert not (tmp_path / "tidl_artifacts").exists() or not any(
        (tmp_path / "tidl_artifacts").iterdir()
    )
