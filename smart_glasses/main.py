from __future__ import annotations

import asyncio
import base64
import logging
import time
from contextlib import asynccontextmanager
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .config import Settings, get_settings
from .audio import JetsonAudioQueue
from .metrics import QueryMetricsLogger
from .perception import DepthEstimator, FastSamSegmenter, ObstacleAnalyzer, YoloDetector
from .query_pipeline import GeminiReasoner, QueryService
from .schemas import FrameIngestResponse, HealthResponse, ObstacleState, QueryRequest, QueryResponse
from .state import SharedState


def decode_frame_from_bytes(image_bytes: bytes) -> np.ndarray:
    if not image_bytes:
        raise ValueError("Empty frame bytes")
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Failed to decode image bytes")
    return frame


def decode_data_url(data_url: str) -> bytes:
    payload = data_url
    if "," in data_url:
        payload = data_url.split(",", maxsplit=1)[1]
    return base64.b64decode(payload)


def build_app() -> FastAPI:
    settings = get_settings()
    state = SharedState(session_history_size=settings.session_history_size)

    depth = DepthEstimator(model_id=settings.depth_model, invert=settings.depth_invert)
    obstacle_analyzer = ObstacleAnalyzer(
        center_roi_top=settings.web_obstacle_roi_top,
        center_roi_bottom=settings.web_obstacle_roi_bottom,
    )
    detector = YoloDetector(model_name=settings.yolo_model)
    segmenter = FastSamSegmenter(model_name=settings.fastsam_model)
    reasoner = GeminiReasoner(api_key=settings.gemini_api_key, model_name=settings.gemini_model)
    jetson_audio = JetsonAudioQueue(settings.logs_dir / "jetson_audio_outbox")
    metrics = QueryMetricsLogger(csv_path=settings.logs_dir / "query_metrics.csv")
    query_service = QueryService(
        settings=settings,
        state=state,
        depth=depth,
        detector=detector,
        segmenter=segmenter,
        reasoner=reasoner,
        metrics=metrics,
    )

    depth_task: asyncio.Task[Any] | None = None

    async def depth_worker() -> None:
        interval = 1.0 / max(0.5, settings.depth_fps)
        while True:
            started = time.perf_counter()
            frame_pack = state.get_latest_frame()
            if frame_pack is not None:
                frame_id, _, frame = frame_pack
                try:
                    closeness = await asyncio.to_thread(depth.estimate_closeness, frame)
                    obstacle = obstacle_analyzer.analyze(closeness)
                    obstacle["timestamp"] = time.time()
                    obstacle["frame_id"] = frame_id
                    state.update_depth(closeness_map=closeness, obstacle=obstacle)
                except Exception:
                    # Keep loop alive on model/inference errors.
                    pass

            elapsed = time.perf_counter() - started
            await asyncio.sleep(max(0.0, interval - elapsed))

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        nonlocal depth_task
        depth_task = asyncio.create_task(depth_worker())
        yield
        if depth_task:
            depth_task.cancel()
            try:
                await depth_task
            except asyncio.CancelledError:
                pass

    app = FastAPI(title="Smart Wearable Glasses Server", version="0.1.0", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.mount("/static", StaticFiles(directory=str(settings.static_dir)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(settings.static_dir / "index.html")

    @app.get("/api/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        frame_pack = state.get_latest_frame()
        frame_available = frame_pack is not None and (time.time() - frame_pack[1]) <= settings.frame_stale_seconds
        return HealthResponse(
            status="ok",
            frame_available=frame_available,
            depth_loop_active=depth_task is not None and not depth_task.done(),
            yolo_available=detector.available,
            fastsam_available=segmenter.available,
            gemini_available=reasoner.available,
            audio_device_connected=jetson_audio.device_connected(),
            frame_id=frame_pack[0] if frame_available and frame_pack is not None else 0,
            web_obstacle_warn_score=settings.web_obstacle_warn_score,
            web_obstacle_clear_score=settings.web_obstacle_clear_score,
            web_obstacle_min_center_margin=settings.web_obstacle_min_center_margin,
            web_obstacle_clear_center_margin=settings.web_obstacle_clear_center_margin,
            web_obstacle_confirm_frames=settings.web_obstacle_confirm_frames,
            web_obstacle_clear_frames=settings.web_obstacle_clear_frames,
            web_obstacle_alert_repeat_seconds=settings.web_obstacle_alert_repeat_seconds,
        )

    @app.get("/api/audio/next")
    async def next_audio() -> Response:
        message = jetson_audio.next_message()
        if message is None:
            return Response(status_code=204, headers={"Cache-Control": "no-store"})
        return Response(
            content=message.wav_bytes,
            media_type="audio/wav",
            headers={"X-Audio-ID": message.audio_id, "Cache-Control": "no-store"},
        )

    @app.post("/api/audio/ack")
    async def acknowledge_audio(request: Request) -> JSONResponse:
        body = await request.json()
        audio_id = str(body.get("audio_id", ""))
        played = bool(body.get("played", False))
        if not jetson_audio.acknowledge(audio_id, played):
            raise HTTPException(status_code=404, detail="Audio message is no longer queued")
        return JSONResponse({"status": "played" if played else "retrying"})

    @app.post("/api/frame", response_model=FrameIngestResponse)
    async def ingest_frame(request: Request) -> FrameIngestResponse:
        content_type = request.headers.get("content-type", "")
        image_bytes: bytes | None = None

        if "multipart/form-data" in content_type:
            form = await request.form()
            upload = form.get("file") or form.get("frame")
            if upload is None:
                raise HTTPException(status_code=400, detail="Expected multipart with 'file' or 'frame'")
            image_bytes = await upload.read()
        elif content_type.startswith("image/"):
            image_bytes = await request.body()
        else:
            body = await request.json()
            encoded = body.get("image")
            if not encoded:
                raise HTTPException(status_code=400, detail="Send image bytes, multipart file, or {image: base64}")
            image_bytes = decode_data_url(encoded)

        try:
            frame = decode_frame_from_bytes(image_bytes)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        frame_id, ts = state.update_frame(frame)
        return FrameIngestResponse(frame_id=frame_id, timestamp=ts)

    @app.get("/api/frame/latest.jpg")
    async def latest_frame() -> Response:
        frame_pack = state.get_latest_frame()
        if frame_pack is None:
            raise HTTPException(status_code=404, detail="No frame available")

        _, _, frame = frame_pack
        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to encode frame")

        return Response(
            content=buffer.tobytes(),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/state/obstacle", response_model=ObstacleState)
    async def obstacle_state() -> ObstacleState:
        return ObstacleState(**state.get_obstacle())

    @app.get("/api/state/session")
    async def session_state() -> JSONResponse:
        return JSONResponse(
            {
                "history": state.get_session_history(),
                "pois": state.get_pois(),
                "last_query": state.get_last_query_result(),
            }
        )

    @app.post("/api/query", response_model=QueryResponse)
    async def query(req: QueryRequest) -> QueryResponse:
        try:
            result = await asyncio.to_thread(query_service.run_query, req.query)
            audio_queued = False
            if req.speak:
                try:
                    audio_queued = await asyncio.to_thread(jetson_audio.enqueue, result.get("answer", ""))
                except Exception:  # noqa: BLE001
                    logging.getLogger(__name__).exception("Could not synthesize Jetson answer audio")
            return QueryResponse(
                **result,
                audio_queued=audio_queued,
                audio_device_connected=jetson_audio.device_connected(),
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"Query pipeline failed: {exc}") from exc

    @app.get("/api/metrics/export")
    async def export_metrics() -> FileResponse:
        csv_path = settings.logs_dir / "query_metrics.csv"
        if not csv_path.exists():
            raise HTTPException(status_code=404, detail="No metrics available yet")
        return FileResponse(csv_path, filename="query_metrics.csv", media_type="text/csv")

    return app


app = build_app()
