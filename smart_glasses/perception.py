from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image


@dataclass
class Detection:
    label: str
    confidence: float
    bbox_xyxy: list[float]


def _normalize_map(depth_map: np.ndarray) -> np.ndarray:
    dmin = float(np.min(depth_map))
    dmax = float(np.max(depth_map))
    if dmax <= dmin:
        return np.zeros_like(depth_map, dtype=np.float32)
    return ((depth_map - dmin) / (dmax - dmin)).astype(np.float32)


def _bucket_range(score: float) -> str:
    if score >= 0.67:
        return "near"
    if score >= 0.38:
        return "medium"
    return "far"


def x_to_position(x_center: float, width: int) -> str:
    left_cut = width / 3.0
    right_cut = 2.0 * width / 3.0
    if x_center < left_cut:
        return "left"
    if x_center < right_cut:
        return "center"
    return "right"


def bbox_to_mask(shape_hw: tuple[int, int], bbox_xyxy: list[float]) -> np.ndarray:
    h, w = shape_hw
    x1, y1, x2, y2 = bbox_xyxy
    x1 = max(0, min(w - 1, int(x1)))
    x2 = max(0, min(w, int(x2)))
    y1 = max(0, min(h - 1, int(y1)))
    y2 = max(0, min(h, int(y2)))
    mask = np.zeros((h, w), dtype=bool)
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = True
    return mask


def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    intersection = float(np.logical_and(mask_a, mask_b).sum())
    union = float(np.logical_or(mask_a, mask_b).sum())
    if union <= 0:
        return 0.0
    return intersection / union


def mask_closeness_score(closeness: np.ndarray, mask: np.ndarray) -> float:
    if mask is None or not np.any(mask):
        return 0.0
    return float(np.percentile(closeness[mask], 85))


def mask_to_bbox_xyxy(mask: np.ndarray) -> list[float] | None:
    ys, xs = np.where(mask)
    if ys.size == 0 or xs.size == 0:
        return None
    x1 = float(xs.min())
    y1 = float(ys.min())
    x2 = float(xs.max() + 1)
    y2 = float(ys.max() + 1)
    return [x1, y1, x2, y2]


class DepthEstimator:
    def __init__(self, model_id: str, invert: bool = True) -> None:
        self.model_id = model_id
        self.invert = invert
        self._lock = threading.Lock()
        self._pipe = None

    def _ensure_loaded(self) -> None:
        if self._pipe is not None:
            return
        from transformers import pipeline

        self._pipe = pipeline(
            task="depth-estimation",
            model=self.model_id,
            device="cpu",
        )

    def estimate_closeness(self, frame_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)

        with self._lock:
            self._ensure_loaded()
            out = self._pipe(img)

        if isinstance(out, list):
            out = out[0]

        if "predicted_depth" in out:
            depth_data = out["predicted_depth"]
            depth_np = np.array(depth_data.squeeze().cpu().numpy(), dtype=np.float32)
        else:
            depth_pil = out["depth"]
            depth_np = np.array(depth_pil, dtype=np.float32)

        norm = _normalize_map(depth_np)
        return (1.0 - norm if self.invert else norm).astype(np.float32)


class ObstacleAnalyzer:
    def __init__(self, center_roi_top: float = 0.25, center_roi_bottom: float = 0.85) -> None:
        self.center_roi_top = min(0.9, max(0.0, center_roi_top))
        self.center_roi_bottom = min(1.0, max(self.center_roi_top + 0.05, center_roi_bottom))

    def analyze(self, closeness: np.ndarray) -> dict[str, Any]:
        h, w = closeness.shape
        one_third = w // 3
        sectors = {
            "left": closeness[:, :one_third],
            "center": closeness[:, one_third:2 * one_third],
            "right": closeness[:, 2 * one_third:],
        }

        scores = {
            name: float(np.percentile(sector, 90)) if sector.size else 0.0
            for name, sector in sectors.items()
        }

        direction = max(scores, key=scores.get)
        score = scores[direction]
        y1 = min(h - 1, int(h * self.center_roi_top))
        y2 = max(y1 + 1, min(h, int(h * self.center_roi_bottom)))
        forward_roi = closeness[y1:y2]
        forward_sectors = {
            "left": forward_roi[:, :one_third],
            "center": forward_roi[:, one_third:2 * one_third],
            "right": forward_roi[:, 2 * one_third:],
        }
        forward_scores = {
            name: float(np.percentile(sector, 90)) if sector.size else 0.0
            for name, sector in forward_sectors.items()
        }
        center_forward_score = forward_scores["center"]
        center_side_score = max(forward_scores["left"], forward_scores["right"])
        return {
            "direction": direction,
            "range": _bucket_range(score),
            "score": score,
            "timestamp": 0.0,
            "frame_shape": [h, w],
            "sector_scores": scores,
            "center_forward_score": center_forward_score,
            "center_side_score": center_side_score,
            "center_forward_margin": center_forward_score - center_side_score,
            "forward_sector_scores": forward_scores,
        }


class YoloDetector:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()
        self.available = False
        self.last_error: str | None = None
        self._try_load()

    def _try_load(self) -> None:
        try:
            from ultralytics import YOLO

            self._model = YOLO(self.model_name)
            self.available = True
            self.last_error = None
        except Exception as exc:  # noqa: BLE001
            self.available = False
            self._model = None
            self.last_error = str(exc)

    def detect(self, frame_bgr: np.ndarray, conf: float = 0.25) -> list[Detection]:
        if not self.available or self._model is None:
            return []

        with self._lock:
            results = self._model.predict(source=frame_bgr, conf=conf, verbose=False)

        if not results:
            return []

        detections: list[Detection] = []
        result = results[0]
        boxes = getattr(result, "boxes", None)
        names = getattr(result, "names", {}) or {}
        if boxes is None:
            return detections

        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i])
            label = str(names.get(cls_id, cls_id))
            confidence = float(boxes.conf[i])
            bbox = [float(x) for x in boxes.xyxy[i].tolist()]
            detections.append(Detection(label=label, confidence=confidence, bbox_xyxy=bbox))
        return detections


class FastSamSegmenter:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()
        self.available = False
        self.last_error: str | None = None
        self._try_load()

    def _try_load(self) -> None:
        try:
            from ultralytics import YOLO

            self._model = YOLO(self.model_name)
            self.available = True
            self.last_error = None
        except Exception as exc:  # noqa: BLE001
            self.available = False
            self._model = None
            self.last_error = str(exc)

    def segment(self, frame_bgr: np.ndarray) -> list[np.ndarray]:
        if not self.available or self._model is None:
            return []

        with self._lock:
            results = self._model.predict(
                source=frame_bgr,
                conf=0.25,
                imgsz=int(os.getenv("FASTSAM_IMGSZ", "1024")),
                iou=0.9,
                retina_masks=True,
                verbose=False,
            )

        if not results:
            return []

        result = results[0]
        masks = getattr(result, "masks", None)
        if masks is None or masks.data is None:
            return []

        data = masks.data
        if hasattr(data, "cpu"):
            data = data.cpu().numpy()
        mask_list = [(m > 0.5) for m in data]
        return mask_list


def attach_masks_to_detections(
    detections: list[Detection],
    masks: list[np.ndarray],
    frame_shape: tuple[int, int],
) -> list[np.ndarray]:
    assigned: list[np.ndarray] = []
    h, w = frame_shape
    for det in detections:
        det_mask = bbox_to_mask((h, w), det.bbox_xyxy)
        if not masks:
            assigned.append(det_mask)
            continue

        best_mask = det_mask
        best_iou = 0.0
        for candidate in masks:
            iou = mask_iou(det_mask, candidate)
            if iou > best_iou:
                best_iou = iou
                best_mask = candidate

        if best_iou < 0.05:
            best_mask = det_mask
        assigned.append(best_mask)
    return assigned


def masks_to_region_detections(
    masks: list[np.ndarray],
    frame_shape: tuple[int, int],
    max_regions: int = 6,
    min_area_ratio: float = 0.006,
) -> tuple[list[Detection], list[np.ndarray]]:
    h, w = frame_shape
    frame_area = float(h * w)
    candidates: list[tuple[float, list[float], np.ndarray]] = []

    for mask in masks:
        area = float(mask.sum())
        if area <= 0:
            continue
        area_ratio = area / max(frame_area, 1.0)
        if area_ratio < min_area_ratio:
            continue
        bbox = mask_to_bbox_xyxy(mask)
        if bbox is None:
            continue
        candidates.append((area_ratio, bbox, mask))

    candidates.sort(key=lambda item: item[0], reverse=True)
    candidates = candidates[:max_regions]

    dets: list[Detection] = []
    det_masks: list[np.ndarray] = []
    for idx, (area_ratio, bbox, mask) in enumerate(candidates, start=1):
        confidence = min(0.99, 0.30 + (1.8 * area_ratio))
        dets.append(
            Detection(
                label=f"region_{idx}",
                confidence=float(confidence),
                bbox_xyxy=bbox,
            )
        )
        det_masks.append(mask)
    return dets, det_masks


def compute_poi_record(
    det: Detection,
    mask: np.ndarray,
    closeness: np.ndarray,
    frame_width: int,
) -> dict[str, Any]:
    x1, y1, x2, y2 = det.bbox_xyxy
    cx = (x1 + x2) / 2.0
    closeness_score = mask_closeness_score(closeness, mask)
    return {
        "label": det.label,
        "confidence": round(det.confidence, 4),
        "bbox_xyxy": [round(v, 2) for v in det.bbox_xyxy],
        "position": x_to_position(cx, frame_width),
        "range": _bucket_range(closeness_score),
        "closeness_score": round(closeness_score, 4),
    }


def select_top_pois(
    pois: list[dict[str, Any]],
    query_text: str,
    max_pois: int,
) -> list[dict[str, Any]]:
    q = query_text.lower()

    def score(poi: dict[str, Any]) -> float:
        label_bonus = 0.35 if poi["label"].lower() in q else 0.0
        center_bonus = 0.15 if poi["position"] == "center" else 0.0
        return (
            (0.45 * float(poi["confidence"]))
            + (0.40 * float(poi["closeness_score"]))
            + center_bonus
            + label_bonus
        )

    ranked = sorted(pois, key=score, reverse=True)
    return ranked[:max_pois]
