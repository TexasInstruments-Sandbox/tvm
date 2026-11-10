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
"""Graphviz/SVG visualizer for a partitioned Relax module.

Renders ``main`` as a dataflow graph. Each ``Codegen="tidl"`` subgraph is drawn
as a blue boundary box containing its composite (TIDL-offloaded) nodes; every
other node (executed by TVM on the host/C7x scalar path) is drawn outside the
boxes in grey. Mirrors the Relay visualizer in neo-tvm's
``relay/backend/contrib/tidl/visualize.py``.

Only the ``dot`` executable is needed (no ``graphviz`` Python package).
"""

import html
import shutil
import subprocess
from typing import Dict, List, Optional

from tvm import relax
from tvm.ir import IRModule

_TIDL_FILL = "#cfe8ff"
_TIDL_BORDER = "#1f6fd1"
_HOST_FILL = "#eeeeee"
_INPUT_FILL = "#fff2cc"


def _sinfo_label(var) -> str:
    """Short ``(1,64,56,56) f32`` style label for a Var's struct info."""
    try:
        sinfo = var.struct_info
    except Exception:  # noqa: BLE001
        return ""
    if isinstance(sinfo, relax.TensorStructInfo):
        dt = str(sinfo.dtype).replace("float", "f").replace("uint", "u").replace("int", "i")
        if sinfo.shape is None:
            return dt
        dims = ",".join(str(getattr(d, "value", d)) for d in sinfo.shape.values)
        return f"({dims}) {dt}"
    if isinstance(sinfo, relax.TupleStructInfo):
        return f"Tuple[{len(sinfo.fields)}]"
    return ""


def _op_name(call: relax.Call, local_fns: Dict) -> str:
    op = call.op
    if isinstance(op, relax.Var):
        fn = local_fns.get(op)
        if fn is not None and fn.attrs and "Composite" in fn.attrs:
            return str(fn.attrs["Composite"])
        return str(op.name_hint)
    if isinstance(op, relax.GlobalVar):
        return str(op.name_hint)
    if isinstance(op, relax.ExternFunc):
        return str(op.global_symbol)
    name = str(op.name)
    if name in ("relax.call_tir", "relax.call_dps_packed") and call.args:
        if isinstance(call.args[0], (relax.GlobalVar, relax.ExternFunc)):
            a = call.args[0]
            return str(getattr(a, "name_hint", getattr(a, "global_symbol", name)))
    return name.replace("relax.", "", 1)


def _inner_ops(fn: relax.Function) -> List[str]:
    """Op names inside a composite function body, in order."""
    ops = []
    for blk in fn.body.blocks:
        for b in blk.bindings:
            v = getattr(b, "value", None)
            if isinstance(v, relax.Call) and hasattr(v.op, "name"):
                ops.append(str(v.op.name).replace("relax.", "", 1))
    return ops


class _Builder:
    def __init__(self, mod: IRModule):
        self.mod = mod
        self.lines: List[str] = []
        self.edges: List[str] = []
        self._n = 0
        # Var -> per-field source ids, for tuple-valued results
        self.fields: Dict = {}
        # Same numbering as tidl_import (module order of Codegen="tidl" funcs),
        # so box N matches subgraphN_net.bin.
        self.sg_ids = {
            gv: i
            for i, (gv, f) in enumerate(
                (g, f) for g, f in mod.functions.items()
                if isinstance(f, relax.Function) and f.attrs and f.attrs.get("Codegen") == "tidl"
            )
        }

    def _id(self) -> str:
        self._n += 1
        return f"n{self._n}"

    def _node(self, nid, title, sub, fill, indent, border="#555555", tooltip=""):
        label = f"<<b>{html.escape(title)}</b>"
        for line in sub:
            label += f'<br/><font point-size="9">{html.escape(line)}</font>'
        label += ">"
        self.lines.append(
            f'{indent}{nid} [label={label}, fillcolor="{fill}", color="{border}", '
            f'tooltip="{html.escape(tooltip or title)}"];'
        )

    def _srcs(self, expr, env) -> List[str]:
        if isinstance(expr, relax.Var):
            return list(env.get(expr, []))
        if isinstance(expr, relax.Tuple):
            out: List[str] = []
            for f in expr.fields:
                out.extend(self._srcs(f, env))
            return out
        if isinstance(expr, relax.TupleGetItem):
            tv = expr.tuple_value
            if isinstance(tv, relax.Var) and tv in self.fields:
                return list(self.fields[tv][expr.index])
            return self._srcs(tv, env)
        return []

    def _record_fields(self, var, expr, env):
        """Remember per-field sources when *expr* is (or returns) a Tuple."""
        if isinstance(expr, relax.Tuple):
            self.fields[var] = [self._srcs(f, env) for f in expr.fields]
        elif isinstance(expr, relax.Var) and expr in self.fields:
            self.fields[var] = self.fields[expr]

    def _edge(self, srcs, dst):
        for s in dict.fromkeys(srcs):
            self.edges.append(f"  {s} -> {dst};")

    def _walk(self, func: relax.Function, env: Dict, in_tidl: bool, indent: str):
        """Emit nodes for *func*'s bindings; return node ids of its result."""
        local_fns: Dict = {}
        for blk in func.body.blocks:
            for b in blk.bindings:
                var, val = b.var, getattr(b, "value", None)
                if isinstance(val, relax.Function):
                    local_fns[var] = val
                    continue
                if isinstance(val, relax.Call):
                    self._call(var, val, env, local_fns, in_tidl, indent)
                elif isinstance(val, (relax.Tuple, relax.TupleGetItem, relax.Var)):
                    env[var] = self._srcs(val, env)
                    self._record_fields(var, val, env)
        return self._srcs(func.body.body, env), func.body.body

    def _call(self, var, call, env, local_fns, in_tidl, indent):
        arg_srcs: List[str] = []
        for a in call.args:
            arg_srcs.extend(self._srcs(a, env))

        callee = call.op
        if isinstance(callee, relax.GlobalVar):
            fn = self.mod[callee]
            if isinstance(fn, relax.Function) and fn.attrs and fn.attrs.get("Codegen") == "tidl":
                self._cluster(var, callee, fn, call, env, arg_srcs)
                return

        name = _op_name(call, local_fns)
        shape = _sinfo_label(var)
        nid = self._id()
        if in_tidl:
            fn = local_fns.get(callee) if isinstance(callee, relax.Var) else None
            short = name.replace("tidl.", "", 1)
            inner = _inner_ops(fn) if fn is not None else []
            if inner == [short]:
                inner = []
            sub = ([", ".join(inner)] if inner else []) + [shape]
            self._node(nid, short, [s for s in sub if s], _TIDL_FILL, indent, _TIDL_BORDER, name)
        else:
            tidl_stub = name.startswith("tidl_subgraph")
            fill, border = (_TIDL_FILL, _TIDL_BORDER) if tidl_stub else (_HOST_FILL, "#555555")
            self._node(nid, name, [shape] if shape else [], fill, indent, border)
        self._edge(arg_srcs, nid)
        env[var] = [nid]

    def _cluster(self, var, gv, fn, call, env, arg_srcs):
        cid = self._id()
        self.lines.append(f"  subgraph cluster_{cid} {{")
        self.lines.append(f'    label=<<b>TIDL subgraph {self.sg_ids.get(gv, "?")}</b><br/><font point-size="9">'
                          f"{html.escape(str(gv.name_hint)[-60:])}</font>>;")
        self.lines.append(f'    style="rounded,filled"; fillcolor="#f4f9ff"; '
                          f'color="{_TIDL_BORDER}"; penwidth=2; fontsize=12;')
        inner_env: Dict = {}
        for p, a in zip(fn.params, call.args):
            inner_env[p] = self._srcs(a, env)
        outs, ret = self._walk(fn, inner_env, True, "    ")
        self.lines.append("  }")
        env[var] = outs
        self._record_fields(var, ret, inner_env)

    def build(self) -> str:
        main = self.mod["main"]
        env: Dict = {}
        self.lines.append("digraph relax_tidl {")
        self.lines.append('  rankdir=TB; compound=true; fontname="Helvetica";')
        self.lines.append('  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11];')
        self.lines.append('  edge [color="#666666"];')
        for p in main.params:
            nid = self._id()
            self._node(nid, f"Input: {p.name_hint}", [_sinfo_label(p)], _INPUT_FILL, "  ")
            self.lines[-1] = self.lines[-1].replace("rounded,filled", "filled")
            env[p] = [nid]
        outs, _ = self._walk(main, env, False, "  ")
        out = self._id()
        self._node(out, "Output", [], _INPUT_FILL, "  ")
        self._edge(outs, out)
        # legend
        self.lines.append('  subgraph cluster_legend { label="Legend"; style=dashed; fontsize=10;')
        self.lines.append(f'    l1 [label="TIDL (C7x/MMA)", fillcolor="{_TIDL_FILL}", color="{_TIDL_BORDER}"];')
        self.lines.append(f'    l2 [label="TVM (not offloaded)", fillcolor="{_HOST_FILL}", color="#555555"];')
        self.lines.append("    l1 -> l2 [style=invis]; }")
        return "\n".join(self.lines + self.edges + ["}"])


def relax_to_dot(mod: IRModule) -> str:
    """Return Graphviz DOT source for the partitioned Relax module."""
    return _Builder(mod).build()


def visualize_relax_graph(mod: IRModule, filename: str) -> Optional[str]:
    """Write ``<filename>.dot`` and ``<filename>.svg`` for *mod*.

    Returns the SVG path, or ``None`` if the ``dot`` executable is missing.
    """
    dot_src = relax_to_dot(mod)
    with open(filename + ".dot", "w") as f:
        f.write(dot_src)
    exe = shutil.which("dot")
    if exe is None:
        return None
    svg = filename + ".svg"
    subprocess.run([exe, "-Tsvg", filename + ".dot", "-o", svg], check=True)
    return svg
