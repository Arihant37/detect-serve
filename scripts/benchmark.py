"""Latency and throughput.

python -m scripts.benchmark                       # in-process: model only, and pre+model+NMS
python -m scripts.benchmark --url http://127.0.0.1:8000 --concurrency 4   # a running server
"""
import argparse
import json
import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from detector import Detector, preprocess
from scripts.evaluate import MODELS


def stats(seconds):
    ms = np.array(seconds) * 1000
    return {"p50_ms": round(float(np.percentile(ms, 50)), 1),
            "p95_ms": round(float(np.percentile(ms, 95)), 1),
            "images_per_s": round(1000 / float(ms.mean()), 2)}


def timed(fn, items):
    out = []
    for item in items:
        start = time.perf_counter()
        fn(item)
        out.append(time.perf_counter() - start)
    return out


def local(files, rounds, threads):
    images = [cv2.imread(str(f)) for f in files]
    blobs = [preprocess(i)[0] for i in images]
    detectors = {k: Detector(v, threads) for k, v in MODELS.items()}
    times = {k: ([], []) for k in MODELS}
    for r in range(rounds):  # alternate variants so laptop heat/turbo drift hits all of them
        for name, d in detectors.items():
            timed(d.infer, blobs[:5])  # warm-up, discarded
            times[name][0].extend(timed(d.infer, blobs))
            times[name][1].extend(timed(d.detect, images))
            print(f"round {r + 1} {name} model p50 {np.median(times[name][0]) * 1000:.1f} ms")
    return {
        "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
        "onnxruntime": ort.__version__, "threads": threads or "default",
        "images": len(files), "rounds": rounds,
        "variants": {k: {"size_mb": round(Path(MODELS[k]).stat().st_size / 1e6, 1),
                         "model_only": stats(m), "with_pre_post": stats(e)}
                     for k, (m, e) in times.items()},
    }


def http(url, files, concurrency):
    import httpx

    payloads = [f.read_bytes() for f in files]
    with httpx.Client(base_url=url, timeout=60) as client:
        def one(data):
            start = time.perf_counter()
            client.post("/detect", files={"file": ("a.jpg", data)}).raise_for_status()
            return time.perf_counter() - start

        for data in payloads[:5]:
            one(data)
        start = time.perf_counter()
        with ThreadPoolExecutor(concurrency) as pool:
            latencies = list(pool.map(one, payloads))
        wall = time.perf_counter() - start
    result = stats(latencies)
    result["images_per_s"] = round(len(payloads) / wall, 2)  # wall clock, not mean latency
    return {"concurrency": concurrency, "requests": len(payloads), **result}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--images", type=int, default=100)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--out", help="write JSON here")
    a = p.parse_args()
    split = json.loads(Path("data/coco/split.json").read_text())
    files = [Path("data/coco/images") / i["file_name"] for i in split["eval"][:a.images]]
    result = http(a.url, files, a.concurrency) if a.url else local(files, a.rounds, a.threads)
    print(json.dumps(result, indent=2))
    if a.out:
        Path(a.out).parent.mkdir(exist_ok=True)
        Path(a.out).write_text(json.dumps(result, indent=2))
