# Depth-Aware Scene Understanding

This repository contains the depth-aware, voice-interactive scene-understanding application and its research artifacts. The saved evidence, evaluation scope, limitations, and handoff are maintained in [`knowledge_base/README.md`](knowledge_base/README.md).

## Current software path

- FastAPI serves the page at `/` and accepts frames at `POST /api/frame`.
- The browser page requests camera permission after **Start camera** is selected, shows the live preview, and uploads reduced-size JPEG frames to the server. The Jetson service sends one 640×480 camera frame every six seconds and polls the speech queue once per second.
- `POST /api/query` runs the existing detector, segmentation/region, POI, depth, VLM, and verification path.
- When **Speak answers through Jetson headphones** is checked, the laptop synthesizes the answer and queues a WAV; the Jetson service plays it through its USB audio output at full mixer volume.
- The Jetson D455 runs a separate local depth monitor. It reads sensor-scaled Z16 frames and speaks “Obstacle ahead. Please stop.” plus a short double beep when the center-forward region remains within the configured distance; cloud questions and answers continue on the laptop. This prototype is not a certified mobility aid.
- The Jetson camera and depth services are managed by `systemd`; both start at boot and can be started manually with `sudo systemctl start sceneawareness-camera sceneawareness-depth-monitor` on the Nano.
- The site also monitors the center sector of its live relative-depth estimate. Select **Enable site obstacle alerts** once to allow a spoken warning and double buzzer through the browser computer's audio output. It confirms close estimates across fresh frames and clears after the depth estimate recovers. This browser cue uses monocular relative depth, not the Jetson D455's calibrated distance.
- Session turns and the last selected POIs are available at `GET /api/state/session`.
- Query metrics can be exported at `GET /api/metrics/export` after at least one query has been logged.

The laptop's monocular depth values are relative estimates, not calibrated metres. The Jetson collision cue uses the D455's calibrated depth scale, but its center-region thresholds are a prototype and have not been validated as a mobility safety system. The depth model can use CPU and may be slow. Gemini responses require an API key; the pipeline has a conservative fallback when the VLM is unavailable.

## Run locally

Use Python 3.11 or newer in a virtual environment. Check `python3 --version` first; the system Python on this Mac is 3.9.6, which is too old for this project. If your newer interpreter is named `python3.12`, use it to create the environment:

```bash
cd /Users/abhiramabhiram/sceneawareness
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Set `GEMINI_API_KEY` in your shell if using Gemini, then start the server:

```bash
export GEMINI_API_KEY="your-key"
./run.sh
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in Chrome. Start the Nano service with `sudo systemctl start sceneawareness-camera` on the device. The server binds to `0.0.0.0` so the Jetson on the same trusted LAN can upload frames and retrieve answer audio; set `SERVER_HOST=127.0.0.1` to restrict it to this computer. For device details, see [`device/jetson/README.md`](device/jetson/README.md).

First model startup may download model weights. Dependencies include PyTorch, Transformers, OpenCV, Ultralytics, and Google GenAI; installation size and runtime depend on the machine.

## Main files

- `smart_glasses/main.py` — FastAPI routes and background depth loop.
- `smart_glasses/audio.py` — laptop speech synthesis and durable Jetson audio outbox.
- `smart_glasses/perception.py` — depth, obstacle, YOLO, and FastSAM helpers.
- `smart_glasses/query_pipeline.py` — query orchestration, POI packaging, VLM reasoning, and verification.
- `smart_glasses/state.py` — shared frame, depth, POI, and session state.
- `smart_glasses/metrics.py` — query metrics CSV logging.
- `smart_glasses/static/index.html` — camera, query, and results page.
- `run.sh` — starts the server, loading `GEMINI_API_KEY` from a git-ignored `.env` (see `.env.example`).
- `docs/` — `PROJECT.md` (status/handoff), `MODELS.md` (sourced model comparison), `EVALUATION.md` (metrics), `LITERATURE.md`; `docs/archive/` holds earlier notes, `docs/sources/` the recovered ChatGPT sources.
- `presentation/final/` — final 17-slide defense presentation; `presentation/build/` — editable deck source and validation receipt.
- `documents/` — Phase 2 review report in DOCX and PDF; `knowledge_base/README.md` — project evidence, results, limitations, and handoff context.
- `report/` — earlier M.Tech report source and figures; `scripts/finetune_yolo_egocentric.py` — egocentric detector adaptation experiment.
- `samples/` — sample image for smoke tests. `legacy/` — earlier scripts kept for reference. `scripts/` — webcam uploader.

Keep application observations separate from model benchmarks. Record hardware, checkpoint, dataset split, and metric definitions for any new evaluation.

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
- audio queue status for the Jetson headphones
- detections list
- selected POIs
- mask previews (base64)
- latency breakdown
- verification flags (`verified`, `used_retry`, `conservative_fallback`)

### Export metrics

```bash
curl -o query_metrics.csv http://127.0.0.1:8000/api/metrics/export
```

The Jetson service consumes `/api/audio/next` and confirms playback at `/api/audio/ack`.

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
- `DEPTH_MODEL` default `Intel/dpt-hybrid-midas` (`run.sh` sets `depth-anything/Depth-Anything-V2-Small-hf`)
- `FASTSAM_IMGSZ` default `1024` (`run.sh` sets `640`)
- `DEPTH_INVERT` default `true`
- `YOLO_MODEL` default `yolov8n.pt`
- `FASTSAM_MODEL` default `FastSAM-s.pt`
- `PIPELINE_VARIANT` default `depth_infused` (`rgb_baseline` for baseline ablation)
- `MAX_POIS` default `3`
- `GEMINI_MODEL` default `gemini-2.5-flash`
- `FRAME_STALE_SECONDS` default `8.0` (keeps a six-second Jetson capture current between frames)
- `WEB_OBSTACLE_WARN_SCORE`, `WEB_OBSTACLE_CLEAR_SCORE`, `WEB_OBSTACLE_MIN_CENTER_MARGIN`, `WEB_OBSTACLE_CLEAR_CENTER_MARGIN`, `WEB_OBSTACLE_CONFIRM_FRAMES`, `WEB_OBSTACLE_CLEAR_FRAMES`, `WEB_OBSTACLE_ALERT_REPEAT_SECONDS`, and `WEB_OBSTACLE_ROI_TOP`/`WEB_OBSTACLE_ROI_BOTTOM` tune the browser's lower-center alert. It requires the center to look distinctly closer than both adjacent regions over multiple fresh frames.
- `SERVER_HOST` default `0.0.0.0`; use `127.0.0.1` for laptop-only access
- `SERVER_PORT` default `8000`
- `JETSON_TTS_VOICE` default `Aman` (macOS `say` voice used for Jetson audio)
- `CLAUDE_FALLBACK` default `1`: if Gemini is unavailable or out of quota, the Claude Code CLI (your own login, no API key) answers instead; set `0` to disable. `CLAUDE_BIN`, `CLAUDE_TIMEOUT` (default 90 s) tune it.

## Notes for milestone demo

- If `ultralytics` model weights are unavailable, detection/segmentation gracefully fall back and the server still runs.
- If Gemini key is missing or fails, pipeline returns conservative non-hallucinated summaries.
- Latencies per query are logged to CSV automatically at:
  - `smart_glasses/logs/query_metrics.csv`


## Quick start

Copy `.env.example` to `.env` and set `GEMINI_API_KEY`, then run `./run.sh` and open http://127.0.0.1:8000/ in Chrome. The Jetson service provides the camera feed and headphone playback. Voice: **Speak** asks by microphone (Chrome speech recognition); checked **Speak answers through Jetson headphones** sends answer audio to the Nano.

For a single Mac-side launcher that starts the app, installs/starts the Jetson camera, audio, and depth services over SSH, and opens Chrome, copy `.env.example` to `.env`, configure `JETSON_HOST_PRIMARY` (and optional `JETSON_HOST_FALLBACK`), then run [`start_sceneawareness_demo.sh`](start_sceneawareness_demo.sh). It prompts for SSH/sudo credentials without saving them and discovers the Mac's address on the route to the Nano. The Jetson services start automatically at boot; when the network or laptop address changes, run the launcher again to update the server address.
