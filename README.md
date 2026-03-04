# Smart Wearable Glasses (Server-Centric Prototype)

This repo now contains a college-friendly, server-centric prototype where the device only streams frames and the server handles depth, obstacle awareness, query-based scene understanding, Gemini reasoning, verification, session memory, and CSV metrics logging.

## What is implemented

- `POST /api/frame`: ingest camera frame (raw `image/jpeg`, multipart, or base64 JSON).
- Continuous depth loop (always-on) using monocular depth estimation.
- `GET /api/state/obstacle`: returns directional obstacle state.
- `POST /api/query`: runs on-demand pipeline:
  - YOLO detection
  - FastSAM segmentation (fallback to bbox masks)
  - POI packaging with position + near/medium/far
  - Gemini 2.5 Flash reasoning
  - hallucination cross-check + one strict retry
  - conservative fallback if mismatch persists
- Session context memory (recent turns + POIs).
- `GET /api/metrics/export`: CSV export for report latency table.
- Minimal dashboard UI at `/`.
- Device-side webcam streamer script.

## Project layout

- `/Users/abhiramkamini/Downloads/de/smart_glasses/main.py` FastAPI app + endpoints + depth loop
- `/Users/abhiramkamini/Downloads/de/smart_glasses/perception.py` depth / obstacle / YOLO / FastSAM helpers
- `/Users/abhiramkamini/Downloads/de/smart_glasses/query_pipeline.py` query orchestration + Gemini + verification
- `/Users/abhiramkamini/Downloads/de/smart_glasses/state.py` shared frame/depth/session state
- `/Users/abhiramkamini/Downloads/de/smart_glasses/metrics.py` CSV logger
- `/Users/abhiramkamini/Downloads/de/smart_glasses/static/index.html` dashboard
- `/Users/abhiramkamini/Downloads/de/scripts/webcam_uploader.py` webcam uploader

## Setup

1. Activate environment and install dependencies:

```bash
cd /Users/abhiramkamini/Downloads/de
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. Set Gemini key (AI Studio key):

```bash
export GEMINI_API_KEY="YOUR_KEY_HERE"
```

3. Run server:

```bash
uvicorn smart_glasses.main:app --host 0.0.0.0 --port 8000 --reload
```

4. Run webcam streamer in another terminal:

```bash
source venv/bin/activate
python /Users/abhiramkamini/Downloads/de/scripts/webcam_uploader.py --server http://127.0.0.1:8000 --fps 8 --show
```

5. Open dashboard:

- [http://127.0.0.1:8000](http://127.0.0.1:8000)

## Core API

### Ingest frame

```bash
curl -X POST http://127.0.0.1:8000/api/frame \
  -H "Content-Type: image/jpeg" \
  --data-binary @sample.jpg
```

### Obstacle state

```bash
curl http://127.0.0.1:8000/api/state/obstacle
```

Response:

```json
{
  "direction": "center",
  "range": "medium",
  "score": 0.53,
  "timestamp": 1760000000.0
}
```

### Query pipeline

```bash
curl -X POST http://127.0.0.1:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"query":"What is in front of me?"}'
```

Returns:

- 2-line grounded answer
- detections list
- selected POIs
- mask previews (base64)
- latency breakdown
- verification flags (`verified`, `used_retry`, `conservative_fallback`)

### Export metrics

```bash
curl -o query_metrics.csv http://127.0.0.1:8000/api/metrics/export
```

### Baseline vs depth-infused report flow

1. Start server in baseline mode:

```bash
export PIPELINE_VARIANT=rgb_baseline
uvicorn smart_glasses.main:app --host 0.0.0.0 --port 8000
```

2. Run fixed query batch and capture baseline CSV:

```bash
python3 /Users/abhiramkamini/Downloads/de/scripts/run_query_batch.py \
  --queries-file /Users/abhiramkamini/Downloads/de/reports/eval_queries.txt \
  --image /Users/abhiramkamini/Downloads/de/data.png \
  --repeat 2 \
  --output-csv /Users/abhiramkamini/Downloads/de/reports/metrics_baseline.csv
```

3. Restart server in depth-infused mode and repeat to capture depth CSV:

```bash
export PIPELINE_VARIANT=depth_infused
uvicorn smart_glasses.main:app --host 0.0.0.0 --port 8000
```

```bash
python3 /Users/abhiramkamini/Downloads/de/scripts/run_query_batch.py \
  --queries-file /Users/abhiramkamini/Downloads/de/reports/eval_queries.txt \
  --image /Users/abhiramkamini/Downloads/de/data.png \
  --repeat 2 \
  --output-csv /Users/abhiramkamini/Downloads/de/reports/metrics_depth.csv
```

4. Build side-by-side markdown report:

```bash
python3 /Users/abhiramkamini/Downloads/de/scripts/generate_depth_report.py \
  --input /Users/abhiramkamini/Downloads/de/reports/metrics_depth.csv \
  --baseline-csv /Users/abhiramkamini/Downloads/de/reports/metrics_baseline.csv \
  --output /Users/abhiramkamini/Downloads/de/reports/depth_vs_baseline_report.md
```

## Environment knobs

- `DEPTH_FPS` default `4.0`
- `DEPTH_MODEL` default `Intel/dpt-hybrid-midas`
- `DEPTH_INVERT` default `true`
- `YOLO_MODEL` default `yolov8n.pt`
- `FASTSAM_MODEL` default `FastSAM-s.pt`
- `PIPELINE_VARIANT` default `depth_infused` (`rgb_baseline` for baseline ablation)
- `MAX_POIS` default `3`
- `GEMINI_MODEL` default `gemini-2.5-flash`
- `FRAME_STALE_SECONDS` default `4.0`

## Notes for milestone demo

- If `ultralytics` model weights are unavailable, detection/segmentation gracefully fall back and the server still runs.
- If Gemini key is missing or fails, pipeline returns conservative non-hallucinated summaries.
- Latencies per query are logged to CSV automatically at:
  - `/Users/abhiramkamini/Downloads/de/smart_glasses/logs/query_metrics.csv`
