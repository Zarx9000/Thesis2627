"""Count parameters and MACs of an ONNX detector, split per output branch.

Purpose: reproducible Params (M) and GMACs for the model comparison table (STM32N6 vs Autoware).
Counts MACs of Conv, ConvTranspose, MatMul and Gemm only (the operators that dominate CNN detectors);
element-wise ops, Resize and Softmax are ignored, as in thop/fvcore conventions. One MAC = one multiply-add.

Branch split: for every graph output, the nodes it depends on are found by walking the graph backwards. A node
feeding only output X is counted under X; a node feeding several outputs is "shared" (for YOLOX-seg: the backbone).
So "detection only" = shared + detection head, which is what a node detector would need.

Inputs:  one or more ONNX files; optional --size to override a static square input (H = W = size) before shape
         inference (works only when the graph has no hard-coded spatial shapes; the script reports a failure then).
Outputs: a table on stdout and, with --csv, one row per model and branch appended to a CSV.

Usage (from the repository root, M03_offline_analysis venv):
  python M03_offline_analysis/model_comparison/scripts/onnx_profile.py \
      M02_autoware_nuscenes_replay/data/ml_models/tensorrt_yolox/yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls.onnx
  python .../onnx_profile.py model.onnx --size 256 --csv M03_offline_analysis/model_comparison/results/profile.csv
"""
import argparse
import csv
import datetime
import os
from collections import defaultdict

import numpy as np
import onnx
from onnx import shape_inference


def set_square_input(model, size):
    """Overwrite the spatial dims of the first 4-D input and drop stale value_info."""
    inp = model.graph.input[0]
    dims = inp.type.tensor_type.shape.dim
    dims[0].dim_value = 1                   # batch 1 (also replaces a dynamic batch dim)
    if size:
        dims[2].dim_value = size
        dims[3].dim_value = size
    del model.graph.value_info[:]
    for o in model.graph.output:            # output shapes depend on the input; let inference redo them
        for d in o.type.tensor_type.shape.dim:
            d.Clear()
    return model


def shapes_of(model):
    """Map tensor name -> list of dims (ints, 0 when unknown)."""
    out = {}
    for vi in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output):
        out[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
    for t in model.graph.initializer:
        out[t.name] = list(t.dims)
    return out


def shapes_by_running(model):
    """Fallback when static inference leaves shapes unknown: run the graph once on zeros (CPU) and record the
    shape of every intermediate tensor. Costs one forward pass; the values are irrelevant."""
    import onnxruntime as ort
    m = onnx.ModelProto()
    m.CopyFrom(model)
    have = {o.name for o in m.graph.output}
    for n in m.graph.node:
        for o in n.output:
            if o and o not in have:
                m.graph.output.append(onnx.ValueInfoProto(name=o))
                have.add(o)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL   # keep the original node names
    sess = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
    inp = model.graph.input[0]
    x = np.zeros([d.dim_value for d in inp.type.tensor_type.shape.dim], dtype=np.float32)
    names = [o.name for o in sess.get_outputs()]
    vals = sess.run(names, {inp.name: x})
    out = {n: list(v.shape) for n, v in zip(names, vals)}
    for t in model.graph.initializer:
        out[t.name] = list(t.dims)
    return out


def node_macs(node, shp, attrs):
    """MACs of one node, or 0 for operators that are not counted."""
    op = node.op_type
    if op in ("Conv", "ConvTranspose"):
        w = shp.get(node.input[1])
        y = shp.get(node.output[0])
        if not w or not y or 0 in y:
            raise ValueError(f"unknown shape at {node.name or node.output[0]}")
        if op == "Conv":                      # w = [Cout, Cin/g, kh, kw]; every output element costs Cin/g*kh*kw
            return int(np.prod(y)) * int(np.prod(w[1:]))
        x = shp.get(node.input[0])            # ConvTranspose w = [Cin, Cout/g, kh, kw]: each input element
        return int(np.prod(x)) * int(np.prod(w[1:]))   # is spread over Cout/g*kh*kw outputs
    if op in ("MatMul", "Gemm"):
        a, y = shp.get(node.input[0]), shp.get(node.output[0])
        if not a or not y or 0 in y:
            raise ValueError(f"unknown shape at {node.name or node.output[0]}")
        k = a[-1] if not (op == "Gemm" and attrs.get("transA", 0)) else a[0]
        return int(np.prod(y)) * k
    return 0


def profile(path, size=None):
    model = onnx.load(path)
    in_dims0 = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    if size or 0 in in_dims0:
        model = set_square_input(model, size)
    model = shape_inference.infer_shapes(model, strict_mode=False)
    g = model.graph
    shp = shapes_of(model)
    init = {t.name: t for t in g.initializer}

    producer = {}
    for n in g.node:
        for o in n.output:
            producer[o] = n

    # which graph outputs each node contributes to
    reach = defaultdict(set)
    for out in g.output:
        stack, seen = [out.name], set()
        while stack:
            t = stack.pop()
            n = producer.get(t)
            if n is None or id(n) in seen:
                continue
            seen.add(id(n))
            reach[id(n)].add(out.name)
            stack.extend(n.input)

    def count(shapes):
        m = defaultdict(int)
        for n in g.node:
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
            outs = reach.get(id(n), set())
            m[next(iter(outs)) if len(outs) == 1 else ("shared" if outs else "dead")] += node_macs(n, shapes, attrs)
        return m

    shape_source = "onnx shape inference"
    try:
        macs = count(shp)
    except ValueError:
        shp = shapes_by_running(model)
        shape_source = "onnxruntime forward pass"
        macs = count(shp)

    params = defaultdict(int)
    counted_inits = set()
    for n in g.node:
        outs = reach.get(id(n), set())
        key = next(iter(outs)) if len(outs) == 1 else ("shared" if outs else "dead")
        for i in n.input:
            if i in init and i not in counted_inits:
                counted_inits.add(i)
                params[key] += int(np.prod(init[i].dims)) if init[i].dims else 1

    in_dims = [d.dim_value for d in g.input[0].type.tensor_type.shape.dim]
    out_dims = {o.name: [d.dim_value for d in o.type.tensor_type.shape.dim] for o in g.output}
    ops = defaultdict(int)
    for n in g.node:
        ops[n.op_type] += 1
    return dict(model=os.path.basename(path), input=in_dims, outputs=out_dims, macs=dict(macs), shapes=shape_source,
                params=dict(params), ops=dict(ops), opset=[o.version for o in model.opset_import if o.domain in ("", "ai.onnx")])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("onnx", nargs="+")
    ap.add_argument("--size", type=int, default=None, help="override square input size")
    ap.add_argument("--csv", default=None, help="append rows to this CSV")
    args = ap.parse_args()
    rows = []
    for p in args.onnx:
        r = profile(p, args.size)
        print(f"\n{r['model']}  input {r['input']}  opset {r['opset']}  (shapes from {r['shapes']})")
        print(f"  outputs: {r['outputs']}")
        print(f"  ops: {r['ops']}")
        branches = sorted(set(r["macs"]) | set(r["params"]))
        for b in branches:
            print(f"  {b:12s} params {r['params'].get(b, 0) / 1e6:8.3f} M   MACs {r['macs'].get(b, 0) / 1e9:9.3f} G")
        tot_p, tot_m = sum(r["params"].values()), sum(r["macs"].values())
        print(f"  {'TOTAL':12s} params {tot_p / 1e6:8.3f} M   MACs {tot_m / 1e9:9.3f} G")
        for b in branches + ["TOTAL"]:
            rows.append(dict(date=datetime.date.today().isoformat(), model=r["model"], input_hw=f"{r['input'][2]}x{r['input'][3]}",
                             branch=b, params_M=round((tot_p if b == "TOTAL" else r["params"].get(b, 0)) / 1e6, 4),
                             GMACs=round((tot_m if b == "TOTAL" else r["macs"].get(b, 0)) / 1e9, 4), label="MEASURED (ONNX graph count)"))
    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        new = not os.path.exists(args.csv)
        with open(args.csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
