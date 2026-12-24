"""YOLOX-s (official COCO ONNX release) pre/post-processing around an onnxruntime session."""
import cv2
import numpy as np
import onnxruntime as ort

SIZE = 640
CLASSES = (
    "person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,"
    "stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,"
    "backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,"
    "baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,"
    "fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,"
    "cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,"
    "cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,"
    "hair drier,toothbrush"
).split(",")


def preprocess(img):
    """BGR image -> (1x3x640x640 float32, scale). Top-left letterbox, 0-255 range, no mean/std."""
    h, w = img.shape[:2]
    scale = min(SIZE / h, SIZE / w)
    nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
    canvas = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas.transpose(2, 0, 1)[None].astype(np.float32), scale


def _grid():
    cells, strides = [], []
    for s in (8, 16, 32):
        n = SIZE // s
        x, y = np.meshgrid(np.arange(n), np.arange(n))
        cells.append(np.stack((x, y), 2).reshape(-1, 2))
        strides.append(np.full((n * n, 1), s))
    return np.concatenate(cells), np.concatenate(strides)


GRID, STRIDES = _grid()


def postprocess(raw, scale, shape, conf=0.25, iou=0.45):
    """raw: 8400x85 head output. Returns [(x1, y1, x2, y2, score, class_id)] in original pixels."""
    scores = raw[:, 4:5] * raw[:, 5:]  # objectness * class probability
    rows, cls = np.nonzero(scores > conf)
    if rows.size == 0:
        return []
    scores = scores[rows, cls]
    xy = (raw[rows, :2] + GRID[rows]) * STRIDES[rows]
    wh = np.exp(raw[rows, 2:4]) * STRIDES[rows]
    boxes = np.concatenate((xy - wh / 2, wh), 1) / scale  # x, y, w, h
    keep = cv2.dnn.NMSBoxesBatched(boxes.tolist(), scores.tolist(), cls.tolist(), conf, iou)
    h, w = shape[:2]
    out = []
    for i in np.asarray(keep).reshape(-1):
        x, y, bw, bh = boxes[i]
        x1, x2 = np.clip((x, x + bw), 0, w)
        y1, y2 = np.clip((y, y + bh), 0, h)
        out.append((float(x1), float(y1), float(x2), float(y2), float(scores[i]), int(cls[i])))
    return sorted(out, key=lambda d: -d[4])


class Detector:
    def __init__(self, path, threads=0):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads  # 0 = onnxruntime default
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def infer(self, blob):
        return self.session.run(None, {self.input_name: blob})[0][0]

    def detect(self, img, conf=0.25, iou=0.45):
        blob, scale = preprocess(img)
        return postprocess(self.infer(blob), scale, img.shape, conf, iou)


def draw(img, detections):
    out = img.copy()
    for x1, y1, x2, y2, score, cls in detections:
        p = (int(x1), int(y1))
        cv2.rectangle(out, p, (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(out, f"{CLASSES[cls]} {score:.2f}", (p[0], max(12, p[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    return out
