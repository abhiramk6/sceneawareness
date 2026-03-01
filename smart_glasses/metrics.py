from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any


class QueryMetricsLogger:
    HEADER = [
        "timestamp",
        "query_id",
        "query",
        "t_detection_ms",
        "t_segmentation_ms",
        "t_gemini_ms",
        "t_total_ms",
        "num_detections",
        "num_pois",
        "verified",
        "used_retry",
        "conservative_fallback",
    ]

    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.HEADER)
                writer.writeheader()

    def log(self, row: dict[str, Any]) -> None:
        payload = {
            "timestamp": int(time.time()),
            "query_id": row.get("query_id", ""),
            "query": row.get("query", ""),
            "t_detection_ms": row.get("t_detection_ms", 0.0),
            "t_segmentation_ms": row.get("t_segmentation_ms", 0.0),
            "t_gemini_ms": row.get("t_gemini_ms", 0.0),
            "t_total_ms": row.get("t_total_ms", 0.0),
            "num_detections": row.get("num_detections", 0),
            "num_pois": row.get("num_pois", 0),
            "verified": row.get("verified", False),
            "used_retry": row.get("used_retry", False),
            "conservative_fallback": row.get("conservative_fallback", False),
        }
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.HEADER)
            writer.writerow(payload)
