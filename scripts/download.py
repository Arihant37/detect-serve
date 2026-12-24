"""Download public files. `model` needs only the standard library (used by the Dockerfile).

python -m scripts.download model
python -m scripts.download coco --eval 500 --calib 100
"""
import argparse
import hashlib
import json
import random
import re
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx"
MODEL_SHA256 = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMG_URL = "http://images.cocodataset.org/val2017/"
COCO = Path("data/coco")


def fetch(url, dest):
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    urllib.request.urlretrieve(url, part)
    part.replace(dest)  # never leave a half file under the final name


def model():
    dest = Path("models/yolox_s.onnx")
    fetch(MODEL_URL, dest)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    if digest != MODEL_SHA256:
        raise SystemExit(f"checksum mismatch for {dest}: {digest}")
    print(dest, "ok")


def coco(n_eval, n_calib):
    ann = COCO / "instances_val2017.json"
    if not ann.exists():
        archive = COCO / "annotations.zip"
        fetch(ANN_URL, archive)
        with zipfile.ZipFile(archive) as z:  # read one known member, never extractall
            ann.write_bytes(z.read("annotations/instances_val2017.json"))
    images = sorted(json.loads(ann.read_bytes())["images"], key=lambda i: i["id"])
    random.Random(0).shuffle(images)
    # Calibration images are disjoint from evaluation images.
    split = {"eval": images[:n_eval], "calib": images[n_eval:n_eval + n_calib]}

    def get(name):
        if not re.fullmatch(r"\d{12}\.jpg", name):  # the name comes from a downloaded file
            raise SystemExit(f"unexpected file name {name!r}")
        fetch(IMG_URL + name, COCO / "images" / name)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(get, [i["file_name"] for part in split.values() for i in part]))
    (COCO / "split.json").write_text(json.dumps(
        {k: [{"id": i["id"], "file_name": i["file_name"]} for i in v] for k, v in split.items()}))
    print({k: len(v) for k, v in split.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["model", "coco"])
    p.add_argument("--eval", type=int, default=500)
    p.add_argument("--calib", type=int, default=100)
    a = p.parse_args()
    model() if a.what == "model" else coco(a.eval, a.calib)
