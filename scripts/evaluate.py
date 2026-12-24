"""COCO mAP on the downloaded val2017 subset. Run: python -m scripts.evaluate"""
import json
from pathlib import Path

import cv2
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from detector import Detector

MODELS = {"fp32": "models/yolox_s.onnx", "int8_full": "models/yolox_s_int8_full.onnx",
          "int8_nohead": "models/yolox_s_int8_nohead.onnx"}


def main():
    images = json.loads(Path("data/coco/split.json").read_text())["eval"]
    gt = COCO("data/coco/instances_val2017.json")
    category_ids = sorted(gt.getCatIds())  # model class index -> COCO category id
    results = {"images": len(images)}
    for name, path in MODELS.items():
        detector, found = Detector(path), []
        for info in images:
            img = cv2.imread("data/coco/images/" + info["file_name"])
            # conf/iou as in YOLOX's own COCO evaluation
            for x1, y1, x2, y2, score, cls in detector.detect(img, conf=0.001, iou=0.65):
                found.append({"image_id": info["id"], "category_id": category_ids[cls],
                              "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score})
        if found:
            ev = COCOeval(gt, gt.loadRes(found), "bbox")
            ev.params.imgIds = [i["id"] for i in images]
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
            ap, ap50 = float(ev.stats[0]), float(ev.stats[1])
        else:
            ap = ap50 = 0.0
        results[name] = {"mAP50_95": round(ap, 4), "mAP50": round(ap50, 4),
                         "detections": len(found)}
        print(name, results[name])
    Path("results").mkdir(exist_ok=True)
    Path("results/accuracy.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
