"""Count parameters and MACs of a TFLite detector (for models ST publishes only as .tflite).

Purpose : same counting rule as onnx_profile.py: MACs of convolutions, fully connected and batch matmul layers
          only; one MAC = one multiply-add. Params = weights and biases of those layers.
Inputs  : one or more .tflite files (first subgraph is counted).
Outputs : one line per file on stdout; with --csv, one row per file appended (same columns as onnx_profile.csv).
Usage   : python M03_offline_analysis/model_comparison/scripts/tflite_profile.py model.tflite [--csv out.csv]
          (needs the small parser package: pip install tflite)
"""
import argparse
import csv
import datetime
import os

import numpy as np
import tflite


def profile(path):
    with open(path, "rb") as f:
        model = tflite.Model.GetRootAsModel(f.read(), 0)
    graph = model.Subgraphs(0)
    names = {v: k for k, v in vars(tflite.BuiltinOperator).items() if not k.startswith("_")}

    def shape(i):
        return [int(d) for d in graph.Tensors(i).ShapeAsNumpy()]

    def constant(i):
        """True if tensor i is stored in the file (a weight), not computed at run time."""
        return model.Buffers(graph.Tensors(i).Buffer()).DataLength() > 0

    macs, params, counted, ops = 0, 0, set(), {}
    for k in range(graph.OperatorsLength()):
        op = graph.Operators(k)
        code = model.OperatorCodes(op.OpcodeIndex())
        name = names[max(code.BuiltinCode(), code.DeprecatedBuiltinCode())]
        ops[name] = ops.get(name, 0) + 1
        inputs = [int(i) for i in op.InputsAsNumpy()]
        out = shape(int(op.OutputsAsNumpy()[0]))
        if name == "CONV_2D":                       # weights [Cout, kh, kw, Cin/groups]
            macs += int(np.prod(out)) * int(np.prod(shape(inputs[1])[1:]))
        elif name == "DEPTHWISE_CONV_2D":           # weights [1, kh, kw, Cout]
            macs += int(np.prod(out)) * int(np.prod(shape(inputs[1])[1:3]))
        elif name == "FULLY_CONNECTED":             # weights [out, in]
            macs += int(np.prod(out)) * shape(inputs[1])[-1]
        elif name == "BATCH_MATMUL":                # attention block: out elements x inner dimension
            options = tflite.BatchMatMulOptions()
            options.Init(op.BuiltinOptions().Bytes, op.BuiltinOptions().Pos)
            a = shape(inputs[0])
            macs += int(np.prod(out)) * (a[-2] if options.AdjX() else a[-1])
        elif name == "TRANSPOSE_CONV":
            raise ValueError("TRANSPOSE_CONV is not counted by this script")
        else:
            continue
        for i in inputs:
            if i >= 0 and i not in counted and constant(i):
                counted.add(i)
                params += int(np.prod(shape(i)))
    inp = shape(int(graph.InputsAsNumpy()[0]))
    outputs = [shape(int(i)) for i in graph.OutputsAsNumpy()]
    return dict(model=os.path.basename(path), input=inp, outputs=outputs, params=params, macs=macs, ops=ops)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tflite", nargs="+")
    ap.add_argument("--csv", default=None, help="append rows to this CSV")
    args = ap.parse_args()
    rows = []
    for p in args.tflite:
        r = profile(p)
        print(f"{r['model']}  input {r['input']}  outputs {r['outputs']}")
        print(f"  params {r['params'] / 1e6:.3f} M   MACs {r['macs'] / 1e9:.3f} G")
        rows.append(dict(date=datetime.date.today().isoformat(), model=r["model"],
                         input_hw=f"{r['input'][1]}x{r['input'][2]}", branch="TOTAL",
                         params_M=round(r["params"] / 1e6, 4), GMACs=round(r["macs"] / 1e9, 4),
                         label="MEASURED (TFLite graph count)"))
    if args.csv:
        with open(args.csv, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=list(rows[0])).writerows(rows)


if __name__ == "__main__":
    main()
