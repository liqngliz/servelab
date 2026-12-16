"""Single-layer kernel check (HANDOFF.md section 1B.1): FP32 Conv versus INT8 QLinearConv, shapes from WASB.
  python tools/wasb-quant/microconv.py <quant dir>   -> <quant dir>/micro/*.onnx, run by microbench.cjs
Random weights and inputs (seed 7): measures kernel speed only, never accuracy."""
import sys
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

out = Path(sys.argv[1]).resolve() / "micro"
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)
# (channels in, channels out, height, width): stem at full input, then the 1/4-resolution stage.
for cin, cout, h, w in [(9, 64, 288, 512), (64, 64, 144, 256), (64, 64, 72, 128)]:
    tag = f"conv{cin}x{cout}_{h}x{w}"
    wt = numpy_helper.from_array((rng.standard_normal((cout, cin, 3, 3)) * 0.1).astype(np.float32), "w")
    node = helper.make_node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1])
    relu = helper.make_node("Relu", ["c"], ["y"])
    g = helper.make_graph([node, relu], tag, [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, cin, h, w])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, cout, h, w])], [wt])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)  # browser ORT 1.31 reads IR <= 13
    fp = out / f"{tag}-fp32.onnx"
    onnx.save(m, fp)

    class R(CalibrationDataReader):
        def __init__(self): self.n = 4
        def get_next(self):
            if not self.n: return None
            self.n -= 1
            return {"x": rng.uniform(-2, 2, (1, cin, h, w)).astype(np.float32)}
    quantize_static(str(fp), str(out / f"{tag}-int8.onnx"), R(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True)
    print(tag)
