from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as service
from detector import Detector, postprocess, preprocess


class FakeDetector:
    def __init__(self, *args):
        pass

    def detect(self, img, conf=0.25):
        return [(1.0, 2.0, 30.0, 40.0, 0.9, 0)]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(service, "Detector", FakeDetector)
    with TestClient(service.app) as c:
        yield c


def encode(h, w, ext=".jpg"):
    return cv2.imencode(ext, np.zeros((h, w, 3), np.uint8))[1].tobytes()


def post(client, data, path="/detect", **kw):
    return client.post(path, files={"file": ("x.jpg", data)}, **kw)


def test_preprocess_letterbox():
    blob, scale = preprocess(np.zeros((320, 640, 3), np.uint8))
    assert blob.shape == (1, 3, 640, 640) and scale == 1.0
    assert blob[0, 0, 0, 0] == 0 and blob[0, 0, 639, 0] == 114


def test_postprocess_decodes_and_suppresses_duplicates():
    raw = np.zeros((8400, 85), np.float32)
    # two anchors in neighbouring stride-8 cells that decode to the same 80x80 box
    for row, dx in ((81, 0.0), (82, -1.0)):
        raw[row, :4] = dx, 0, np.log(10), np.log(10)
        raw[row, 4], raw[row, 5 + 2] = 1.0, 0.9 if row == 81 else 0.8
    out = postprocess(raw, scale=0.5, shape=(2000, 2000))
    assert len(out) == 1
    x1, y1, x2, y2, score, cls = out[0]
    assert (cls, round(score, 2)) == (2, 0.9)
    assert np.allclose((x1, y1, x2, y2), (0, 0, 96, 96))  # centre (8, 8), clipped at 0, /0.5


def test_detect_json(client):
    body = post(client, encode(48, 64)).json()
    assert (body["width"], body["height"]) == (64, 48)
    assert body["detections"][0]["label"] == "person"


def test_detect_image_returns_jpeg(client):
    r = post(client, encode(48, 64, ".png"), "/detect/image")
    assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"


@pytest.mark.parametrize("data,status", [
    (b"not an image", 415),
    (encode(8, 8, ".bmp"), 415),
    (encode(5001, 5001, ".png"), 413),  # tiny file, too many pixels
    (b"\0" * (service.MAX_BYTES + 1), 413),
])
def test_rejects_bad_uploads(client, data, status):
    assert post(client, data).status_code == status


def test_rejects_chunked_upload_and_bad_conf(client):
    assert client.post("/detect", content=iter([b"abc"])).status_code == 411
    assert post(client, encode(8, 8), params={"conf": 2}).status_code == 422


def test_health_and_metrics(client):
    assert client.get("/health").json()["status"] == "ok"
    post(client, encode(8, 8))
    client.get("/no-such-page")
    text = client.get("/metrics").text
    assert 'detect_requests_total{path="/detect",status="200"}' in text
    assert "detect_inference_seconds_count" in text and "no-such-page" not in text


@pytest.mark.skipif(not Path("models/yolox_s.onnx").exists(), reason="model not downloaded")
def test_real_model_finds_nothing_on_blank_image():
    detector = Detector("models/yolox_s.onnx")
    assert detector.infer(preprocess(np.zeros((64, 64, 3), np.uint8))[0]).shape == (8400, 85)
    assert detector.detect(np.zeros((64, 64, 3), np.uint8), conf=0.5) == []
