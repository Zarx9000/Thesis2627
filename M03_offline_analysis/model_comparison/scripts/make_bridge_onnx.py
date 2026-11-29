"""Make the "bridge" model: Autoware's own YOLOX-s+ detector at a node-sized input (256 or 320 px), FP32 ONNX.

Purpose: step 3 of the model comparison. The same network Autoware runs at 960x960 on the GPU is cut down to what a
camera node would run, so ST Edge AI Developer Cloud can answer "does the Autoware detector fit the STM32N6, and at
which input size". Quantization to int8 is a separate step (quantize_bridge.py, to do) or ST's own quantizer.

What it does:
  1. loads the Autoware ONNX (read-only, from M02_autoware_nuscenes_replay/data/ml_models/tensorrt_yolox/),
  2. removes the semantic segmentation output and every node that feeds only that output (a node sends boxes only),
  3. sets the static input to 1x3xSxS (S must be a multiple of 32; the graph uses scale-factor Resize and
     Reshape(-1), and the YOLOX grid decode is done in C++ by autoware_tensorrt_yolox, not in the graph),
  4. checks the result with onnx.checker and one onnxruntime CPU forward pass, and prints the output shape.
The weights are unchanged (trained by TIER IV at 960 px on their data); accuracy at 256 px is not known until step 4.

Outputs: M03_offline_analysis/model_comparison/models/yolox_splus_det_<S>.onnx (git-ignored; regenerate with this script).
Usage:   python M03_offline_analysis/model_comparison/scripts/make_bridge_onnx.py --sizes 256 320
"""
import argparse
import os

import numpy as np
import onnx

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)                                     # M03_offline_analysis/model_comparison
REPO = os.path.dirname(os.path.dirname(STUDY))                    # repository root
SRC = os.path.join(REPO, "M02_autoware_nuscenes_replay", "data", "ml_models", "tensorrt_yolox",
                   "yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls.onnx")
OUT_DIR = os.path.join(STUDY, "models")
DET_OUTPUT = "output"                                             # [1, N, 4 box + 1 obj + 8 classes]


def detection_only(model):
    """Keep only the detection output and the nodes it depends on."""
    g = model.graph
    producer = {o: n for n in g.node for o in n.output}
    keep, stack = set(), [DET_OUTPUT]
    while stack:
        n = producer.get(stack.pop())
        if n is None or id(n) in keep:
            continue
        keep.add(id(n))
        stack.extend(n.input)
    nodes = [n for n in g.node if id(n) in keep]
    used = {i for n in nodes for i in n.input}
    del g.node[:]
    g.node.extend(nodes)
    outs = [o for o in g.output if o.name == DET_OUTPUT]
    del g.output[:]
    g.output.extend(outs)
    inits = [t for t in g.initializer if t.name in used]
    del g.initializer[:]
    g.initializer.extend(inits)
    return model


def resize_input(model, size):
    if size % 32:
        raise SystemExit(f"input size {size} is not a multiple of 32 (YOLOX strides 8/16/32)")
    dims = model.graph.input[0].type.tensor_type.shape.dim
    dims[0].dim_value, dims[2].dim_value, dims[3].dim_value = 1, size, size
    del model.graph.value_info[:]
    for o in model.graph.output:
        for d in o.type.tensor_type.shape.dim:
            d.Clear()
    return onnx.shape_inference.infer_shapes(model)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sizes", type=int, nargs="+", default=[256, 320])
    args = ap.parse_args()
    import onnxruntime as ort
    os.makedirs(OUT_DIR, exist_ok=True)
    for s in args.sizes:
        m = resize_input(detection_only(onnx.load(SRC)), s)
        onnx.checker.check_model(m)
        path = os.path.join(OUT_DIR, f"yolox_splus_det_{s}.onnx")
        onnx.save(m, path)
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        y = sess.run(None, {m.graph.input[0].name: np.zeros((1, 3, s, s), np.float32)})[0]
        n_expected = sum((s // st) ** 2 for st in (8, 16, 32))
        ops = sorted({n.op_type for n in m.graph.node})
        print(f"{os.path.basename(path)}: output {list(y.shape)} (expected [1, {n_expected}, 13]), "
              f"{len(m.graph.node)} nodes, ops {ops}, {os.path.getsize(path) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
