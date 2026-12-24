# DetectServe

A FastAPI object detection service around the public **YOLOX-s** COCO model
([Megvii YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), Apache-2.0), run with onnxruntime
on CPU, with a measured fp32 vs int8 comparison. The model is pretrained; nothing was trained here.

## In plain words

Send a photo to the web service and it returns the objects it found, as boxes with names. The project also measures what happens when the model is compressed: how much faster it gets and how much accuracy it loses.

## Flow

```mermaid
flowchart LR
    U[Image upload] --> V{Valid JPEG or PNG, within limits?}
    V -- no --> E[Error response]
    V -- yes --> P[Resize and pad]
    P --> M["YOLOX-s on onnxruntime (fp32 or int8)"]
    M --> N[Decode and NMS]
    N --> J[JSON boxes]
    N --> I[Annotated image]
```

## Sample output

![Zebras detected by the service](docs/sample_detection.jpg)

Photo: [original on Flickr](http://farm6.staticflickr.com/5187/5699107573_2059b4c0e1_z.jpg), from COCO val2017, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/); boxes added by this service.

`POST /detect` on the same photo (real response, first lines):

```json
{
 "width": 640,
 "height": 480,
 "inference_ms": 102.0,
 "detections": [
  {
   "label": "zebra",
   "class_id": 22,
   "score": 0.9245,
   "box": [
    14.0,
    284.5,
    199.2,
    424.4
   ]
  },
  {
   "label": "zebra",
   "class_id": 22,
   "score": 0.9083,
   "box": [
    147.1,
    268.7,
    319.2,
    420.2
   ]
  },
  {
   "label": "zebra",
   "class_id": 22,
...
```

## Run it

Windows PowerShell, Python 3.12:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt          # requirements.txt alone is enough to serve
python -m scripts.download model             # about 36 MB, checksum verified
uvicorn app:app
```

```powershell
curl.exe -F "file=@photo.jpg" http://127.0.0.1:8000/detect
curl.exe -F "file=@photo.jpg" "http://127.0.0.1:8000/detect/image?conf=0.4" -o out.jpg
```

| Endpoint | Returns |
|---|---|
| `POST /detect` | JSON: image size, inference time, boxes `[x1,y1,x2,y2]` with label and score |
| `POST /detect/image` | the image with boxes drawn (JPEG) |
| `GET /health` | status and model file name |
| `GET /metrics` | Prometheus: request counts by path and status, inference time histogram |
| `GET /docs` | interactive API docs |

Settings (environment variables): `MODEL_PATH` (default `models/yolox_s.onnx`), `THREADS`
(onnxruntime intra-op threads, 0 = default).

**Input validation:** JPEG or PNG only (checked from content, not file name), 10 MB upload limit
checked before the body is read (a `Content-Length` header is required), 25 megapixel limit
checked from the image header before decoding, `conf` limited to 0.01-1.

## Reproduce the measurements

```powershell
python -m scripts.download coco --eval 500 --calib 100   # about 250 MB of annotations + 600 images
python -m scripts.quantize
python -m scripts.evaluate                               # -> results/accuracy.json
python -m scripts.benchmark --images 100 --rounds 3 --out results/latency.json
python -m scripts.benchmark --images 100 --rounds 3 --out results/latency_run2.json
# with `uvicorn app:app --port 8765` running (MODEL_PATH selects the model):
python -m scripts.benchmark --url http://127.0.0.1:8765 --concurrency 4 --images 100
```

## Results

Machine: Windows 11 laptop, Intel Core Ultra 9 185H (16 cores, 22 threads, mixed performance and
efficiency cores), on AC power, "Balanced" power plan, onnxruntime 1.32.0 with default threads.
It was not an isolated benchmark machine, so expect variation.

Variants:
- `fp32`: the released model.
- `int8_full`: static QDQ quantisation, per-channel weights, MinMax calibration on 100 images.
- `int8_nohead`: the same, but the final head convolutions and output ops stay in float.

### Accuracy: 500 random val2017 images (seed 0), pycocotools

| Variant | mAP@0.5:0.95 | mAP@0.5 | Size |
|---|---|---|---|
| fp32 | 43.95 | 62.63 | 35.9 MB |
| int8_full | 43.14 | 62.06 | 9.3 MB |
| int8_nohead | 43.17 | 62.14 | 9.4 MB |

- int8 costs about 0.8 points of mAP@0.5:0.95 on this subset.
- Keeping the head in float made almost no difference to mAP (+0.03). `int8_full` does output far
  fewer very low score boxes (81.7k vs 106.6k at threshold 0.001), `int8_nohead` 104.1k.
- These are **subset** numbers. They are not comparable with the official full-val2017 figure for
  YOLOX-s (40.5); this sample happens to score higher. Use them to compare the variants.
- The 100 calibration images are not among the 500 evaluation images.

### Latency, in process, one image at a time (milliseconds)

100 images x 3 rounds per variant, variants alternated; the whole benchmark was run twice
(run 1 / run 2). "Full" is pre-processing + model + NMS; JPEG decoding and HTTP are not included.

| Variant | Model p50 | Model p95 | Full p50 | Full p95 | Full images/s |
|---|---|---|---|---|---|
| fp32 | 167 / 179 | 330 / 288 | 185 / 177 | 338 / 271 | 4.8 / 5.4 |
| int8_full | 85 / 93 | 169 / 141 | 98 / 103 | 163 / 145 | 9.8 / 9.5 |
| int8_nohead | 80 / 89 | 190 / 150 | 94 / 100 | 215 / 156 | 8.8 / 9.6 |

int8 is about 2x faster than fp32 at p50. p95 moved by up to about 40 ms between runs, so the two
int8 variants cannot be told apart on speed.

### Through the HTTP API (100 requests, client and server on the same laptop, one run)

| Model | Concurrent requests | p50 ms | p95 ms | images/s |
|---|---|---|---|---|
| fp32 | 1 | 204 | 319 | 4.7 |
| fp32 | 4 | 469 | 664 | 8.2 |
| int8_nohead | 1 | 103 | 145 | 9.2 |
| int8_nohead | 4 | 185 | 295 | 19.5 |

Four concurrent requests give more throughput at the cost of per-request latency. A likely reason
is that one inference does not use all cores well; thread settings were not tuned.

## Things worth knowing

- The released ONNX file is opset 11, and per-channel QDQ needs opset 13. Quantising it directly
  produced a model that onnxruntime refused to load. `scripts/quantize.py` upgrades the opset first
  (on the one image checked, the upgraded fp32 output was identical to the original).
- fp16 was not tried: onnxruntime's x86 CPU kernels mostly compute in fp32, so no useful speed-up
  was expected. That is an expectation, not a measurement.

## Tests

```powershell
python -m pytest -q      # 11 tests; the real-model test is skipped if the model is not downloaded
```

The API tests use a fake detector, so they check the service, not model quality.

## Docker (not tested)

```
docker build -t detect-serve .
docker run -p 8000:8000 detect-serve
```

The Dockerfile has **not been built or run**: the Docker daemon was not running.

## Not done

No GPU, authentication, rate limiting, TLS, batching or deployment. No long-running load or memory
test. Only run on Windows. The model checksum was pinned from the first download of the official
release, not from a checksum published by the authors.
