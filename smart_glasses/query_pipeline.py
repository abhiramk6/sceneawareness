from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .config import Settings
from .metrics import QueryMetricsLogger
from .perception import (
    DepthEstimator,
    Detection,
    FastSamSegmenter,
    YoloDetector,
    attach_masks_to_detections,
    bbox_to_mask,
    compute_poi_record,
    mask_iou,
    masks_to_region_detections,
    select_top_pois,
)
from .state import SharedState

KNOWN_OBJECTS = {
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "train", "boat", "traffic light",
    "fire hydrant", "stop sign", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase",
    "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife",
    "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog",
    "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster",
    "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush", "wall", "door", "stairs", "table", "floor", "window", "bag", "screen",
}

GENERIC_TERMS = {
    "object", "obstacle", "path", "space", "area", "thing", "surface", "scene", "background"
}


@dataclass
class GeminiResult:
    answer: str
    from_model: bool
    error: str | None = None


class GeminiReasoner:
    def __init__(self, api_key: str | None, model_name: str) -> None:
        self.api_key = api_key
        self.model_name = model_name
        self.available = bool(api_key)
        self._client = None
        self._types = None
        if self.available:
            self._try_load_client()

    def _try_load_client(self) -> None:
        try:
            from google import genai
            from google.genai import types

            self._client = genai.Client(api_key=self.api_key)
            self._types = types
            self.available = True
        except Exception:
            self._client = None
            self._types = None
            self.available = False

    def _pil_to_part(self, image: Image.Image) -> Any:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return self._types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png")

    def _truncate_two_lines(self, text: str) -> str:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            return "I am not sure what I am seeing yet."
        if len(lines) >= 2:
            return "\n".join(lines[:2])

        pieces = [p.strip() for p in re.split(r"(?<=[.!?])\s+", lines[0]) if p.strip()]
        if len(pieces) >= 2:
            return "\n".join(pieces[:2])
        return lines[0]

    def _extract_json_array(self, text: str) -> list[dict[str, Any]]:
        match = re.search(r"\[[\s\S]*\]", text)
        if not match:
            return []
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                return [item for item in parsed if isinstance(item, dict)]
        except Exception:
            return []
        return []

    def _depth_to_part(self, depth_map: np.ndarray) -> Any:
        depth_u8 = np.clip(depth_map * 255.0, 0, 255).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        return self._pil_to_part(Image.fromarray(heat_rgb))

    def _label_for_prompt(self, poi: dict[str, Any]) -> str:
        semantic_label = str(poi.get("semantic_label", "")).strip().lower()
        semantic_conf = float(poi.get("semantic_confidence", 0.0))
        if semantic_label and semantic_label != "unknown" and semantic_conf >= 0.62:
            return semantic_label

        hint = str(poi.get("detector_hint", "")).strip().lower()
        hint_conf = float(poi.get("detector_hint_conf", 0.0))
        if hint and hint_conf >= 0.82:
            return hint

        return "object"

    def relabel_region_cuts(self, frame_bgr: np.ndarray, pois: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self.available or self._client is None or self._types is None:
            return pois

        candidates = [poi for poi in pois if poi.get("region_id")]
        if not candidates:
            return pois

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image_parts: list[Any] = []
        region_ids: list[str] = []
        for poi in candidates[:5]:
            x1, y1, x2, y2 = [int(v) for v in poi["bbox_xyxy"]]
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(frame_rgb.shape[1], max(x1 + 1, x2))
            y2 = min(frame_rgb.shape[0], max(y1 + 1, y2))
            crop_img = Image.fromarray(frame_rgb[y1:y2, x1:x2])
            image_parts.append(self._pil_to_part(crop_img))
            region_ids.append(str(poi["region_id"]))

        prompt = (
            "You receive segmented region crops from a wearable camera.\n"
            "Return only JSON array in this exact shape:\n"
            "[{\"region_id\":\"r1\",\"label\":\"chair|unknown\",\"confidence\":0.0-1.0}]\n"
            "Rules:\n"
            "- label must be lowercase, 1-3 words.\n"
            "- if unsure use unknown.\n"
            "- region_id must match this list exactly: " + json.dumps(region_ids)
        )

        try:
            response = self._client.models.generate_content(
                model=self.model_name,
                contents=[*image_parts, prompt],
            )
            text = getattr(response, "text", "") or ""
            rows = self._extract_json_array(text)
        except Exception:
            return pois

        mapped: dict[str, tuple[str, float]] = {}
        for row in rows:
            region_id = str(row.get("region_id", "")).strip()
            label = str(row.get("label", "")).strip().lower()
            conf = float(row.get("confidence", 0.0))
            label = re.sub(r"[^a-z0-9 ]", "", label).strip()
            conf = min(1.0, max(0.0, conf))
            if not region_id or not label:
                continue
            mapped[region_id] = (label, conf)

        updated: list[dict[str, Any]] = []
        for poi in pois:
            copy = dict(poi)
            region_id = str(copy.get("region_id", ""))
            if region_id in mapped:
                label, conf = mapped[region_id]
                copy["semantic_label"] = label
                copy["semantic_confidence"] = round(conf, 3)
                if label != "unknown" and conf >= 0.58:
                    copy["label"] = label
                copy["label_source"] = "sam_cut_gemini"
            updated.append(copy)
        return updated

    def answer(
        self,
        query: str,
        frame_bgr: np.ndarray,
        depth_map: np.ndarray,
        pois: list[dict[str, Any]],
        session_history: list[dict[str, str]],
        obstacle_state: dict[str, Any],
        strict: bool = False,
        include_depth: bool = True,
    ) -> GeminiResult:
        use_gemini = self.available and self._client is not None and self._types is not None

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_part = self._pil_to_part(Image.fromarray(frame_rgb)) if use_gemini else None
        depth_part = self._depth_to_part(depth_map) if (use_gemini and include_depth) else None

        crop_images: list[Image.Image] = []
        crop_parts = []
        for poi in pois:
            x1, y1, x2, y2 = [int(v) for v in poi["bbox_xyxy"]]
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(frame_rgb.shape[1], max(x1 + 1, x2))
            y2 = min(frame_rgb.shape[0], max(y1 + 1, y2))
            crop_img = Image.fromarray(frame_rgb[y1:y2, x1:x2])
            crop_images.append(crop_img)
            if use_gemini:
                crop_parts.append(self._pil_to_part(crop_img))

        last_turns = session_history[-4:]
        safe_history = [{"role": t.get("role", ""), "content": t.get("content", "")} for t in last_turns]

        region_summaries: list[dict[str, Any]] = []
        allowed_object_words: list[str] = []
        for poi in pois:
            prompt_label = self._label_for_prompt(poi)
            if prompt_label != "object":
                allowed_object_words.append(prompt_label)
            region_summaries.append(
                {
                    "region_id": poi.get("region_id"),
                    "label_hint": prompt_label,
                    "position": poi.get("position"),
                    "range": poi.get("range"),
                    "closeness_score": poi.get("closeness_score"),
                    "depth_mean": poi.get("depth_mean"),
                    "depth_p90": poi.get("depth_p90"),
                }
            )

        natural_rules = [
            "Speak like a calm human assistant in everyday language.",
            "Line 2 should answer the user query directly using visible evidence.",
            "If uncertain, say you are not sure instead of guessing.",
            "Two lines maximum.",
        ]
        if include_depth:
            natural_rules.insert(1, "Line 1 should prioritize immediate safety and depth-aware movement advice.")
            natural_rules.insert(3, "Use region depth info (near/medium/far and closeness) before naming objects.")
        else:
            natural_rules.insert(1, "Line 1 should give cautious movement advice using only RGB evidence.")

        strict_rules = [
            "Do not confidently name objects unless they are present in label_hint (not object).",
            "If unsure about object identity, say object instead of guessing a class name.",
        ]

        prompt = {
            "mode": "strict_grounded" if strict else "grounded",
            "persona": "friendly wearable visual guide",
            "query": query,
            "instructions": natural_rules,
            "grounding_rules": strict_rules,
            "region_summaries": region_summaries,
            "allowed_object_words": sorted(set(allowed_object_words)),
            "session_context": safe_history,
            "output_style": "2 short lines, natural speech",
        }
        if include_depth:
            prompt["depth_obstacle_state"] = obstacle_state

        if strict:
            prompt["instructions"].append("Stay conservative: avoid specific object names unless strongly grounded.")

        observation_line = (
            "You are given RGB frame, depth heatmap, region crops, and region depth metadata."
            if include_depth
            else "You are given RGB frame and region crops only (no depth signal)."
        )
        text_prompt = (
            "You are assisting a person wearing smart glasses in real time.\n"
            f"{observation_line}\n"
            f"{json.dumps(prompt, ensure_ascii=True, indent=2)}"
        )

        error = "Gemini client unavailable"
        if use_gemini:
            try:
                contents = [frame_part]
                if include_depth and depth_part is not None:
                    contents.append(depth_part)
                contents.extend(crop_parts)
                contents.append(text_prompt)
                response = self._client.models.generate_content(model=self.model_name, contents=contents)
                text = getattr(response, "text", None) or "I am not sure from this frame."
                return GeminiResult(answer=self._truncate_two_lines(text), from_model=True)
            except Exception as exc:  # noqa: BLE001
                error = str(exc)

        claude_text = self._claude_answer(frame_rgb, depth_map, include_depth, crop_images, text_prompt)
        if claude_text:
            return GeminiResult(answer=self._truncate_two_lines(claude_text), from_model=True)
        return GeminiResult(answer="", from_model=False, error=error)

    def _claude_answer(
        self,
        frame_rgb: np.ndarray,
        depth_map: np.ndarray,
        include_depth: bool,
        crop_images: list[Image.Image],
        text_prompt: str,
    ) -> str | None:
        """Fallback VLM: the Claude Code CLI (uses the user's Claude login, no API key). Set CLAUDE_FALLBACK=0 to disable."""
        if os.getenv("CLAUDE_FALLBACK", "1").strip().lower() in {"0", "false", "no", "off"}:
            return None
        binary = os.getenv("CLAUDE_BIN") or shutil.which("claude") or str(Path.home() / ".local/bin/claude")
        if not Path(binary).exists():
            return None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                Image.fromarray(frame_rgb).save(f"{tmp}/frame.png")
                files = ["frame.png = the RGB camera frame"]
                if include_depth:
                    depth_u8 = np.clip(depth_map * 255.0, 0, 255).astype(np.uint8)
                    heat = cv2.cvtColor(cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
                    Image.fromarray(heat).save(f"{tmp}/depth.png")
                    files.append("depth.png = depth heatmap (warm colours are near)")
                for i, crop in enumerate(crop_images, 1):
                    crop.save(f"{tmp}/crop_{i}.png")
                    files.append(f"crop_{i}.png = region crop {i}, in the order of region_summaries")
                prompt = (
                    f"Use the Read tool to open these image files in {tmp}:\n- " + "\n- ".join(files) + "\n\n"
                    + text_prompt + "\n\nStrict rule: name an object only with a word from allowed_object_words; for anything else (table, chair, mug, shelf, etc.) say 'object' or 'something' and do not name it. Reply with only the two-line answer, no preamble."
                )
                proc = subprocess.run(
                    [binary, "-p", prompt, "--allowedTools", "Read", "--output-format", "text"],
                    cwd=tmp, capture_output=True, text=True, timeout=int(os.getenv("CLAUDE_TIMEOUT", "90")),
                )
            out = (proc.stdout or "").strip()
            return out if proc.returncode == 0 and out else None
        except Exception:  # noqa: BLE001
            return None


class QueryService:
    def __init__(
        self,
        settings: Settings,
        state: SharedState,
        depth: DepthEstimator,
        detector: YoloDetector,
        segmenter: FastSamSegmenter,
        reasoner: GeminiReasoner,
        metrics: QueryMetricsLogger,
    ) -> None:
        self.settings = settings
        self.state = state
        self.depth = depth
        self.detector = detector
        self.segmenter = segmenter
        self.reasoner = reasoner
        self.metrics = metrics

    def _use_depth_infusion(self) -> bool:
        return self.settings.pipeline_variant.strip().lower() != "rgb_baseline"

    def _baseline_obstacle_state(self) -> dict[str, Any]:
        return {
            "direction": "center",
            "range": "unknown",
            "score": 0.0,
            "timestamp": time.time(),
        }

    def _extract_mentions(self, answer: str) -> set[str]:
        text = answer.lower()
        found: set[str] = set()
        for obj in KNOWN_OBJECTS:
            if re.search(rf"\b{re.escape(obj)}\b", text):
                found.add(obj)
        return found

    def _find_hallucinations(self, answer: str, allowed_labels: set[str]) -> list[str]:
        mentions = self._extract_mentions(answer)
        if not mentions:
            return []
        return sorted([m for m in mentions if (m not in allowed_labels and m not in GENERIC_TERMS)])

    def _detector_hint_for_mask(
        self,
        yolo_detections: list[Detection],
        mask: np.ndarray,
        frame_shape: tuple[int, int],
    ) -> tuple[str, float, float] | None:
        best: tuple[str, float, float] | None = None
        for det in yolo_detections:
            det_mask = bbox_to_mask(frame_shape, det.bbox_xyxy)
            iou = mask_iou(mask, det_mask)
            if iou < 0.05:
                continue
            if best is None or (det.confidence * iou) > (best[1] * best[2]):
                best = (det.label.lower(), float(det.confidence), float(iou))
        return best

    def _depth_stats_for_mask(self, depth_map: np.ndarray, mask: np.ndarray) -> dict[str, float]:
        if mask is None or not np.any(mask):
            return {"depth_mean": 0.0, "depth_p90": 0.0, "depth_p50": 0.0}
        vals = depth_map[mask]
        return {
            "depth_mean": round(float(np.mean(vals)), 4),
            "depth_p90": round(float(np.percentile(vals, 90)), 4),
            "depth_p50": round(float(np.percentile(vals, 50)), 4),
        }

    def _spoken_label(self, poi: dict[str, Any]) -> str:
        semantic_label = str(poi.get("semantic_label", "")).strip().lower()
        semantic_conf = float(poi.get("semantic_confidence", 0.0))
        if semantic_label and semantic_label != "unknown" and semantic_conf >= 0.62:
            return semantic_label

        hint = str(poi.get("detector_hint", "")).strip().lower()
        hint_conf = float(poi.get("detector_hint_conf", 0.0))
        if hint and hint_conf >= 0.82:
            return hint

        return "object"

    def _conservative_answer(self, pois: list[dict[str, Any]], obstacle_state: dict[str, Any]) -> str:
        direction = str(obstacle_state.get("direction", "center"))
        distance = str(obstacle_state.get("range", "medium"))

        if distance == "near":
            line1 = f"There is something close on your {direction}; slow down and take a small step."
        else:
            line1 = f"Your immediate path looks mostly clear, with the closest region on your {direction}."

        if not pois:
            line2 = "I am not fully sure about object identity in this frame yet."
            return f"{line1}\n{line2}"

        summary = []
        for poi in pois[:2]:
            summary.append(f"{self._spoken_label(poi)} ({poi['position']}, {poi['range']})")
        line2 = "I can track " + ", ".join(summary) + "."
        return f"{line1}\n{line2}"

    def _build_mask_preview(self, frame_bgr: np.ndarray, mask: np.ndarray, label: str) -> str:
        overlay = frame_bgr.copy()
        color = np.array([40, 200, 255], dtype=np.uint8)
        overlay[mask] = ((0.4 * overlay[mask]) + (0.6 * color)).astype(np.uint8)
        contour_mask = (mask.astype(np.uint8) * 255)
        contours, _ = cv2.findContours(contour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 255), 2)
        cv2.putText(overlay, label, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        ok, buff = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if not ok:
            return ""
        encoded = base64.b64encode(buff.tobytes()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"

    def run_query(self, query: str) -> dict[str, Any]:
        frame_pack = self.state.get_latest_frame()
        if frame_pack is None:
            raise RuntimeError("No frame available yet. Stream frames to /api/frame first.")

        frame_id, frame_ts, frame_bgr = frame_pack
        if time.time() - frame_ts > self.settings.frame_stale_seconds:
            raise RuntimeError("Latest frame is stale. Send fresh frames and retry.")

        query_id = uuid.uuid4().hex[:12]
        t_start = time.perf_counter()

        use_depth_infusion = self._use_depth_infusion()
        if use_depth_infusion:
            depth_map, depth_ts = self.state.get_latest_depth()
            if depth_map is None or (time.time() - depth_ts) > self.settings.frame_stale_seconds:
                depth_map = self.depth.estimate_closeness(frame_bgr)
        else:
            depth_map = np.zeros((frame_bgr.shape[0], frame_bgr.shape[1]), dtype=np.float32)

        if depth_map.shape[:2] != frame_bgr.shape[:2]:
            # The background depth loop can lag behind a source with a different resolution; match the current frame.
            depth_map = cv2.resize(depth_map, (frame_bgr.shape[1], frame_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)

        t_det_start = time.perf_counter()
        yolo_detections = self.detector.detect(frame_bgr)
        t_detection_ms = (time.perf_counter() - t_det_start) * 1000.0

        t_seg_start = time.perf_counter()
        region_detections: list[Detection]
        region_masks: list[np.ndarray]
        sam_masks: list[np.ndarray] = []
        if use_depth_infusion:
            sam_masks = self.segmenter.segment(frame_bgr)
            region_detections, region_masks = masks_to_region_detections(
                masks=sam_masks,
                frame_shape=(frame_bgr.shape[0], frame_bgr.shape[1]),
                max_regions=max(6, self.settings.max_pois + 3),
            )

            # Fallback when segmentation is unavailable: derive regions from detections.
            if not region_detections and yolo_detections:
                region_detections = yolo_detections
                region_masks = attach_masks_to_detections(
                    detections=yolo_detections,
                    masks=sam_masks,
                    frame_shape=(frame_bgr.shape[0], frame_bgr.shape[1]),
                )
        else:
            # Baseline uses detector boxes only and skips depth-infused segmentation stages.
            region_detections = yolo_detections
            region_masks = attach_masks_to_detections(
                detections=yolo_detections,
                masks=[],
                frame_shape=(frame_bgr.shape[0], frame_bgr.shape[1]),
            )

        pois_raw: list[dict[str, Any]] = []
        frame_shape = (frame_bgr.shape[0], frame_bgr.shape[1])
        for idx, (det, mask) in enumerate(zip(region_detections, region_masks), start=1):
            poi = compute_poi_record(
                det=det,
                mask=mask,
                closeness=depth_map,
                frame_width=frame_bgr.shape[1],
            )
            poi["_idx"] = idx - 1
            poi["region_id"] = f"r{idx}"
            poi["source"] = "sam_region" if str(det.label).startswith("region_") else "detector_box"

            stats = self._depth_stats_for_mask(depth_map, mask)
            poi.update(stats)

            hint = self._detector_hint_for_mask(yolo_detections, mask, frame_shape)
            if hint:
                label, conf, iou = hint
                poi["detector_hint"] = label
                poi["detector_hint_conf"] = round(conf, 3)
                poi["detector_hint_iou"] = round(iou, 3)

            if poi["source"] == "sam_region":
                poi["label"] = "object"

            pois_raw.append(poi)

        selected_pois = select_top_pois(pois_raw, query_text=query, max_pois=self.settings.max_pois)
        if use_depth_infusion:
            selected_pois = self.reasoner.relabel_region_cuts(frame_bgr=frame_bgr, pois=selected_pois)
        for poi in selected_pois:
            poi["spoken_label"] = self._spoken_label(poi)

        t_segmentation_ms = (time.perf_counter() - t_seg_start) * 1000.0

        selected_masks: list[np.ndarray] = []
        for poi in selected_pois:
            matched_idx = int(poi.get("_idx", -1))
            if 0 <= matched_idx < len(region_masks):
                selected_masks.append(region_masks[matched_idx])
            else:
                selected_masks.append(np.zeros((frame_bgr.shape[0], frame_bgr.shape[1]), dtype=bool))

        t_gem_start = time.perf_counter()
        session_history = self.state.get_session_history()
        obstacle_state = self.state.get_obstacle() if use_depth_infusion else self._baseline_obstacle_state()
        primary = self.reasoner.answer(
            query=query,
            frame_bgr=frame_bgr,
            depth_map=depth_map,
            pois=selected_pois,
            session_history=session_history,
            obstacle_state=obstacle_state,
            strict=False,
            include_depth=use_depth_infusion,
        )

        used_retry = False
        verified = True
        conservative_fallback = False
        answer_text = primary.answer

        allowed_labels: set[str] = set()
        for poi in selected_pois:
            semantic = str(poi.get("semantic_label", "")).lower().strip()
            semantic_conf = float(poi.get("semantic_confidence", 0.0))
            if semantic and semantic != "unknown" and semantic_conf >= 0.62:
                allowed_labels.add(semantic)
            hint = str(poi.get("detector_hint", "")).lower().strip()
            hint_conf = float(poi.get("detector_hint_conf", 0.0))
            if hint and hint_conf >= 0.85:
                allowed_labels.add(hint)

        if answer_text:
            hallucinated = self._find_hallucinations(answer_text, allowed_labels) if allowed_labels else []
        else:
            hallucinated = []

        if (not primary.from_model) or hallucinated:
            used_retry = True
            strict = self.reasoner.answer(
                query=query,
                frame_bgr=frame_bgr,
                depth_map=depth_map,
                pois=selected_pois,
                session_history=session_history,
                obstacle_state=obstacle_state,
                strict=True,
                include_depth=use_depth_infusion,
            )
            answer_text = strict.answer
            if answer_text:
                hallucinated = self._find_hallucinations(answer_text, allowed_labels) if allowed_labels else []

            if not strict.from_model:
                verified = False
                conservative_fallback = True
                answer_text = self._conservative_answer(selected_pois, obstacle_state=obstacle_state)
            elif hallucinated:
                # Keep the model's useful scene answer, but make the grounding
                # warning visible. Region/detector labels are incomplete, so
                # rejecting the entire response here made every query collapse
                # into the same canned fallback even when Gemini answered.
                verified = False
                conservative_fallback = False

        t_gemini_ms = (time.perf_counter() - t_gem_start) * 1000.0
        t_total_ms = (time.perf_counter() - t_start) * 1000.0

        mask_previews: list[str] = []
        for poi, mask in zip(selected_pois, selected_masks):
            preview = self._build_mask_preview(frame_bgr, mask, str(poi.get("spoken_label", "object")))
            if preview:
                mask_previews.append(preview)

        cleaned_pois = []
        for poi in selected_pois:
            cleaned = {k: v for k, v in poi.items() if not k.startswith("_")}
            cleaned_pois.append(cleaned)

        response = {
            "query_id": query_id,
            "answer": answer_text,
            "verified": verified,
            "used_retry": used_retry,
            "conservative_fallback": conservative_fallback,
            "detections": [
                {
                    "label": d.label,
                    "confidence": round(d.confidence, 4),
                    "bbox_xyxy": [round(v, 2) for v in d.bbox_xyxy],
                }
                for d in yolo_detections
            ],
            "pois": cleaned_pois,
            "mask_previews": mask_previews,
            "latency_ms": {
                "t_detection_ms": round(t_detection_ms, 2),
                "t_segmentation_ms": round(t_segmentation_ms, 2),
                "t_gemini_ms": round(t_gemini_ms, 2),
                "t_total_ms": round(t_total_ms, 2),
            },
            "session_context": {
                "frame_id": frame_id,
                "pipeline_variant": self.settings.pipeline_variant,
                "recent_turns": session_history[-4:],
                "tracked_pois": self.state.get_pois(),
                "obstacle_state": obstacle_state,
            },
        }

        self.state.append_turn(query, answer_text)
        self.state.update_pois(cleaned_pois)
        self.state.set_last_query_result(response)

        self.metrics.log(
            {
                "query_id": query_id,
                "query": query,
                "t_detection_ms": response["latency_ms"]["t_detection_ms"],
                "t_segmentation_ms": response["latency_ms"]["t_segmentation_ms"],
                "t_gemini_ms": response["latency_ms"]["t_gemini_ms"],
                "t_total_ms": response["latency_ms"]["t_total_ms"],
                "num_detections": len(response["detections"]),
                "num_pois": len(response["pois"]),
                "verified": response["verified"],
                "used_retry": response["used_retry"],
                "conservative_fallback": response["conservative_fallback"],
            }
        )

        return response
