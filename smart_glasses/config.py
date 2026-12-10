from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))
    depth_model: str = os.getenv("DEPTH_MODEL", "Intel/dpt-hybrid-midas")
    depth_fps: float = float(os.getenv("DEPTH_FPS", "4.0"))
    depth_invert: bool = _env_bool("DEPTH_INVERT", True)
    yolo_model: str = os.getenv("YOLO_MODEL", "yolov8n.pt")
    fastsam_model: str = os.getenv("FASTSAM_MODEL", "FastSAM-s.pt")
    pipeline_variant: str = os.getenv("PIPELINE_VARIANT", "depth_infused")
    max_pois: int = int(os.getenv("MAX_POIS", "3"))
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    gemini_api_key: str | None = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    session_history_size: int = int(os.getenv("SESSION_HISTORY_SIZE", "10"))
    frame_stale_seconds: float = float(os.getenv("FRAME_STALE_SECONDS", "8.0"))

    project_root: Path = Path(__file__).resolve().parent
    logs_dir: Path = project_root / "logs"
    static_dir: Path = project_root / "static"


def get_settings() -> Settings:
    settings = Settings()
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    settings.static_dir.mkdir(parents=True, exist_ok=True)
    return settings
