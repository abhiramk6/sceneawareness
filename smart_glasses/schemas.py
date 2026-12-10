from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=400)
    speak: bool = True


class ObstacleState(BaseModel):
    direction: str
    range: str
    score: float
    timestamp: float


class DetectionRecord(BaseModel):
    label: str
    confidence: float
    bbox_xyxy: list[float]


class PoiRecord(BaseModel):
    label: str
    confidence: float
    bbox_xyxy: list[float]
    position: str
    range: str
    closeness_score: float


class QueryResponse(BaseModel):
    query_id: str
    answer: str
    verified: bool
    used_retry: bool
    conservative_fallback: bool
    detections: list[DetectionRecord]
    pois: list[PoiRecord]
    mask_previews: list[str]
    latency_ms: dict[str, float]
    session_context: dict[str, Any]
    audio_queued: bool = False
    audio_device_connected: bool = False


class FrameIngestResponse(BaseModel):
    frame_id: int
    timestamp: float


class HealthResponse(BaseModel):
    status: str
    frame_available: bool
    depth_loop_active: bool
    yolo_available: bool
    fastsam_available: bool
    gemini_available: bool
    audio_device_connected: bool = False
