"""WASB variants for the FP32 versus INT8 study (HANDOFF.md section 1).

Usage, from Source:
  python tools/wasb-quant/quantize.py <quant dir>
Reads <quant dir>/manifest.json (WasbQuantDataTests), calibrates on split == "calib" only,
writes <quant dir>/models/<variant>.onnx and <quant dir>/models/variants.json.
"""
import collections
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

SOURCE = Path(__file__).resolve().parents[2]
FP32 = SOURCE / "src/ServeLab.Web/wwwroot/models/wasb_tennis.onnx"
SHAPE = (1, 9, 288, 512)


class Triples(CalibrationDataReader):
    def __init__(self, root, items, name):
        self.files = [root / i["tensor"] for i in items]
        self.name = name
        self.it = iter(self.files)

    def get_next(self):
        f = next(self.it, None)
        return None if f is None else {self.name: np.fromfile(f, dtype=np.float32).reshape(SHAPE)}

    def rewind(self):
        self.it = iter(self.files)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ops(p):
    m = onnx.load(p)
    return dict(collections.Counter(n.op_type for n in m.graph.node))


def optimized_ops(p, level):
    """Operator counts after ONNX Runtime's own graph optimization (the browser runs level 'all')."""
    so = ort.SessionOptions()
    so.graph_optimization_level = level
    out = p.with_suffix(".ortopt.onnx")
    so.optimized_model_filepath = str(out)
    ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])
    counts = ops(out)
    out.unlink()
    return counts


def main():
    root = Path(sys.argv[1]).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    calib = [i for i in manifest["items"] if i["split"] == "calib"]
    assert calib and all(i["recording"] == "owner" for i in calib), "calibration must come from the owner recording only"
    assert sha(FP32) == manifest["modelSha256"]
    out = root / "models"
    out.mkdir(exist_ok=True)
    name = onnx.load(FP32).graph.input[0].name

    pre = out / "fp32-pre.onnx"
    quant_pre_process(str(FP32), str(pre), skip_symbolic_shape=True)  # static input shape; no sympy

    # Offline fusion at the levels the runtime itself applies (basic = constant folding and
    # Conv+BatchNorm style fusions, extended = Conv+activation fusions specific to the CPU provider).
    for level, tag in [(ort.GraphOptimizationLevel.ORT_ENABLE_BASIC, "fp32-ortbasic"),
                       (ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED, "fp32-ortext")]:
        so = ort.SessionOptions()
        so.graph_optimization_level = level
        so.optimized_model_filepath = str(out / f"{tag}.onnx")
        ort.InferenceSession(str(FP32), so, providers=["CPUExecutionProvider"])

    conv = ["Conv"]
    broad = ["Conv", "Add", "Relu", "Resize", "Sigmoid"]
    variants = {
        "qdq-conv-u8s8": dict(fmt=QuantFormat.QDQ, w=QuantType.QInt8, ops=conv),
        "qdq-conv-u8u8": dict(fmt=QuantFormat.QDQ, w=QuantType.QUInt8, ops=conv),
        "qdq-all-u8s8": dict(fmt=QuantFormat.QDQ, w=QuantType.QInt8, ops=broad),
        "qop-all-u8s8": dict(fmt=QuantFormat.QOperator, w=QuantType.QInt8, ops=broad),
        "qop-all-u8u8": dict(fmt=QuantFormat.QOperator, w=QuantType.QUInt8, ops=broad),
        "qdq-all-u8s8-pt": dict(fmt=QuantFormat.QDQ, w=QuantType.QInt8, ops=broad, per_channel=False),
    }
    report = {"fp32": {"file": FP32.name, "sha256": sha(FP32), "bytes": FP32.stat().st_size, "ops": ops(FP32),
                       "opsAfterAll": optimized_ops(FP32, ort.GraphOptimizationLevel.ORT_ENABLE_ALL)},
              "versions": {"onnx": onnx.__version__, "onnxruntime": ort.__version__, "numpy": np.__version__,
                           "python": sys.version.split()[0]},
              "calibration": {"items": len(calib), "source": manifest["calibrationSource"], "method": "MinMax",
                              "manifestSeed": manifest["seed"]}}
    for tag in ["fp32-pre", "fp32-ortbasic", "fp32-ortext"]:
        p = out / f"{tag}.onnx"
        report[tag] = {"file": p.name, "sha256": sha(p), "bytes": p.stat().st_size, "ops": ops(p)}

    for tag, v in variants.items():
        p = out / f"{tag}.onnx"
        t0 = time.time()
        quantize_static(str(pre), str(p), Triples(root, calib, name), quant_format=v["fmt"],
                        activation_type=QuantType.QUInt8, weight_type=v["w"], per_channel=v.get("per_channel", True),
                        op_types_to_quantize=v["ops"], calibrate_method=CalibrationMethod.MinMax)
        entry = {"file": p.name, "sha256": sha(p), "bytes": p.stat().st_size, "ops": ops(p),
                 "format": str(v["fmt"]), "weights": str(v["w"]), "activations": "QUInt8",
                 "perChannel": v.get("per_channel", True), "quantizedOps": v["ops"], "seconds": round(time.time() - t0, 1)}
        try:
            entry["opsAfterAll"] = optimized_ops(p, ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
        except Exception as e:  # noqa: BLE001
            entry["loadError"] = str(e)[:300]
        dup = next((k for k, e in report.items() if e.get("sha256") == entry["sha256"]), None)
        if dup:
            entry["duplicateOf"] = dup  # QOperator ignores QUInt8 weights here: identical bytes
        report[tag] = entry
        print(tag, entry["bytes"], entry.get("opsAfterAll"), flush=True)

    (out / "variants.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
