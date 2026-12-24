"""Static int8 (QDQ) quantisation, two ways. Run: python -m scripts.quantize

int8_full: every supported op.  int8_nohead: the detection head outputs stay in float.
"""
import json
from pathlib import Path

import cv2
import onnx
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                      QuantType, quant_pre_process, quantize_static)

from detector import preprocess


class Reader(CalibrationDataReader):
    def __init__(self, input_name, files):
        self.batches = ({input_name: preprocess(cv2.imread(str(f)))[0]} for f in files)

    def get_next(self):
        return next(self.batches, None)


def head_nodes(model):
    """The last convolution of each head branch and everything after it (box/obj/class outputs).

    Those outputs mix box offsets and probabilities into shared tensors, so one int8 scale for
    them is too coarse.
    """
    producer = {o: n for n in model.graph.node for o in n.output}
    seen, stack = {}, [o.name for o in model.graph.output]
    while stack:
        node = producer.get(stack.pop())
        if node is None or node.name in seen:
            continue
        seen[node.name] = node
        if node.op_type != "Conv":  # stop walking back once we reach a convolution
            stack.extend(node.input)
    return list(seen)


def main():
    split = json.loads(Path("data/coco/split.json").read_text())
    files = [Path("data/coco/images") / i["file_name"] for i in split["calib"]]
    pre = "models/yolox_s_pre.onnx"
    # Per-channel QDQ needs opset >= 13; the released file is opset 11.
    upgraded = onnx.version_converter.convert_version(onnx.load("models/yolox_s.onnx"), 13)
    onnx.save(upgraded, pre)
    quant_pre_process(pre, pre, skip_symbolic_shape=True)  # shapes are static
    model = onnx.load(pre)
    name = model.graph.input[0].name
    for out, exclude in (("int8_full", []), ("int8_nohead", head_nodes(model))):
        dest = f"models/yolox_s_{out}.onnx"
        quantize_static(pre, dest, Reader(name, files), quant_format=QuantFormat.QDQ,
                        per_channel=True, activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QInt8, calibrate_method=CalibrationMethod.MinMax,
                        nodes_to_exclude=exclude)
        print(dest, f"{Path(dest).stat().st_size / 1e6:.1f} MB, {len(exclude)} nodes excluded")


if __name__ == "__main__":
    main()
