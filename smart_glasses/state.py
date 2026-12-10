from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any

import numpy as np


class SharedState:
    def __init__(self, session_history_size: int) -> None:
        self._lock = threading.Lock()
        self._frame_id = 0
        self._latest_frame_bgr: np.ndarray | None = None
        self._latest_frame_ts: float = 0.0

        self._latest_depth_closeness: np.ndarray | None = None
        self._latest_depth_ts: float = 0.0
        self._latest_obstacle: dict[str, Any] = {
            "direction": "center",
            "range": "far",
            "score": 0.0,
            "timestamp": 0.0,
            "frame_id": 0,
            "sector_scores": {"left": 0.0, "center": 0.0, "right": 0.0},
        }

        self._session_history: deque[dict[str, str]] = deque(maxlen=session_history_size)
        self._poi_memory: list[dict[str, Any]] = []
        self._last_query_result: dict[str, Any] = {}

    def update_frame(self, frame_bgr: np.ndarray) -> tuple[int, float]:
        with self._lock:
            self._frame_id += 1
            self._latest_frame_bgr = frame_bgr
            self._latest_frame_ts = time.time()
            return self._frame_id, self._latest_frame_ts

    def get_latest_frame(self) -> tuple[int, float, np.ndarray] | None:
        with self._lock:
            if self._latest_frame_bgr is None:
                return None
            return self._frame_id, self._latest_frame_ts, self._latest_frame_bgr.copy()

    def update_depth(self, closeness_map: np.ndarray, obstacle: dict[str, Any]) -> None:
        with self._lock:
            self._latest_depth_closeness = closeness_map
            self._latest_depth_ts = time.time()
            self._latest_obstacle = obstacle

    def get_latest_depth(self) -> tuple[np.ndarray | None, float]:
        with self._lock:
            if self._latest_depth_closeness is None:
                return None, self._latest_depth_ts
            return self._latest_depth_closeness.copy(), self._latest_depth_ts

    def get_obstacle(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._latest_obstacle)

    def append_turn(self, query: str, answer: str) -> None:
        with self._lock:
            self._session_history.append({"role": "user", "content": query})
            self._session_history.append({"role": "assistant", "content": answer})

    def get_session_history(self) -> list[dict[str, str]]:
        with self._lock:
            return list(self._session_history)

    def update_pois(self, pois: list[dict[str, Any]]) -> None:
        with self._lock:
            self._poi_memory = pois

    def get_pois(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(p) for p in self._poi_memory]

    def set_last_query_result(self, result: dict[str, Any]) -> None:
        with self._lock:
            self._last_query_result = result

    def get_last_query_result(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._last_query_result)
