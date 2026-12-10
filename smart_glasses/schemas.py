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
    frame_id: int = 0
    sector_scores: dict[str, float] = Field(default_factory=dict)
    center_forward_score: float = 0.0
    center_side_score: float = 0.0
    center_forward_margin: float = 0.0
    forward_sector_scores: dict[str, float] = Field(default_factory=dict)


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
    frame_id: int = 0
    web_obstacle_warn_score: float = 0.78
    web_obstacle_clear_score: float = 0.58
    web_obstacle_min_center_margin: float = 0.15
    web_obstacle_clear_center_margin: float = 0.08
    web_obstacle_confirm_frames: int = 3
    web_obstacle_clear_frames: int = 3
    web_obstacle_alert_repeat_seconds: float = 15.0
