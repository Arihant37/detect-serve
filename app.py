"""DetectServe HTTP API. Run: uvicorn app:app"""
import io
import os
import time
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from detector import CLASSES, Detector, draw

MODEL_PATH = os.getenv("MODEL_PATH", "models/yolox_s.onnx")
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000  # a small file can decode to gigabytes, so check the header first

REQUESTS = Counter("detect_requests_total", "HTTP requests", ["path", "status"])
INFERENCE = Histogram("detect_inference_seconds", "Pre-processing + model + NMS time",
                      buckets=(.025, .05, .075, .1, .15, .2, .3, .5, 1, 2, 5))


@asynccontextmanager
async def lifespan(app):
    app.state.detector = Detector(MODEL_PATH, int(os.getenv("THREADS", "0")))  # fail at startup
    yield


app = FastAPI(title="DetectServe", lifespan=lifespan)


@app.middleware("http")
async def limit_and_count(request: Request, call_next):
    response = None
    if request.method == "POST":
        # Reject before the body is read; requiring Content-Length also blocks chunked bypass.
        length = request.headers.get("content-length", "")
        if not length.isdigit():
            response = JSONResponse({"detail": "Content-Length required"}, 411)
        elif int(length) > MAX_BYTES:
            response = JSONResponse({"detail": "upload larger than 10 MB"}, 413)
    try:
        response = response or await call_next(request)
    except Exception:
        REQUESTS.labels(_label(request), 500).inc()
        raise
    REQUESTS.labels(_label(request), response.status_code).inc()
    return response


def _label(request):
    # Only known paths become label values, otherwise URL scanners grow metrics without bound.
    path = request.url.path
    return path if path in ("/detect", "/detect/image", "/health", "/metrics") else "other"


def read_image(file: UploadFile):
    data = file.file.read()
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG", "PNG")) as header:
            width, height = header.size
    except Image.DecompressionBombError:
        raise HTTPException(413, "image has too many pixels")
    except Exception:
        raise HTTPException(415, "not a readable JPEG or PNG")
    if width * height > MAX_PIXELS:
        raise HTTPException(413, "image has too many pixels")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "corrupt image")
    return img


def run(img, conf):
    start = time.perf_counter()
    detections = app.state.detector.detect(img, conf)
    elapsed = time.perf_counter() - start
    INFERENCE.observe(elapsed)
    return detections, elapsed


# Plain `def` routes: FastAPI runs them in a thread pool, so inference does not block the event loop.
@app.post("/detect")
def detect(file: UploadFile, conf: float = Query(0.25, ge=0.01, le=1.0)):
    img = read_image(file)
    detections, elapsed = run(img, conf)
    return {
        "width": img.shape[1],
        "height": img.shape[0],
        "inference_ms": round(elapsed * 1000, 1),
        "detections": [
            {"label": CLASSES[c], "class_id": c, "score": round(s, 4),
             "box": [round(v, 1) for v in (x1, y1, x2, y2)]}
            for x1, y1, x2, y2, s, c in detections
        ],
    }


@app.post("/detect/image", response_class=Response,
          responses={200: {"content": {"image/jpeg": {}}}})
def detect_image(file: UploadFile, conf: float = Query(0.25, ge=0.01, le=1.0)):
    img = read_image(file)
    detections, _ = run(img, conf)
    ok, jpeg = cv2.imencode(".jpg", draw(img, detections))
    if not ok:
        raise HTTPException(500, "could not encode result")
    return Response(jpeg.tobytes(), media_type="image/jpeg")


@app.get("/health")
def health():
    return {"status": "ok", "model": os.path.basename(MODEL_PATH)}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
