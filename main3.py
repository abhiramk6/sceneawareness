#!/usr/bin/env python3
"""
main.py — Prototype pipeline for:

    Depth-Aware Scene Understanding on Wearable Devices
    (Perception + Multimodal Reasoning, no voice I/O yet)

Research mapping
----------------
This file implements the *vision + reasoning* core of the proposed system
for "Depth-Aware Voice-Interactive Scene Understanding on Wearable Devices":

1. Perception Layer (Edge-Friendly Prototype)
   - Monocular depth estimation (relative depth for obstacle proximity)
   - Semantic segmentation via SAM (region-level scene layout)

2. Multimodal Reasoning Layer
   - Gemini VLM consumes: RGB + depth map + segmentation mask
   - Structured JSON metadata (depth stats + mask stats)
   - Prompt enforces:
        * user-centric, wearable perspective ("in front of you")
        * spatial grounding
        * low hallucination (prefer "not sure" to guessing)

Voice I/O and hardware-level optimisations are out-of-scope here and will be
implemented in a separate module (e.g., glasses microphone + TTS).
"""

import argparse
import io
import json
import os
from typing import Dict, Tuple, List

import numpy as np
from PIL import Image
from transformers import pipeline

from google import genai
from google.genai import types


# =====================================================
# 0. GLOBAL CONFIG / CONSTANTS
# =====================================================

# These are "research knobs" you can later swap to edge-optimised models:
#  - SAM → distilled MobileSAM or task-specific segmentation
#  - DPT → FastDepth / lightweight depth CNNs for Pi / Jetson
SAM_MODEL_NAME = "facebook/sam-vit-base"
DEPTH_MODEL_NAME = "Intel/dpt-large"

# For now we force CPU so it runs reliably even on Apple Silicon laptops.
# On Pi / Jetson you will move these to GPU / accelerator if available.


# =====================================================
# 1. SAM VIA HUGGING FACE (SEMANTIC LAYOUT)
#    → "Semantic Segmentation / Layout Submodule"
# =====================================================

_SAM_PIPE = None


def get_sam_pipe():
    """
    Load the SAM "segment everything" pipeline.

    Research note:
    -------------
    In the dissertation this corresponds to the *semantic segmentation
    component* that gives region-level layout of the scene. It is used to
    reason about where objects / surfaces are, not to name them yet.
    """
    global _SAM_PIPE
    if _SAM_PIPE is None:
        _SAM_PIPE = pipeline(
            task="mask-generation",
            model=SAM_MODEL_NAME,
            device="cpu",  # IMPORTANT: avoid MPS float64 issues on Apple Silicon
        )
        print(f"[SAM] Loaded {SAM_MODEL_NAME} (mask-generation, CPU)")
    return _SAM_PIPE


def run_sam_segmentation(image_path: str) -> Tuple[Image.Image, Dict]:
    """
    Run SAM in 'segment everything' mode via the HF pipeline.

    Returns:
      - combined_mask_pil: single-channel mask image with region IDs (1..N)
      - mask_info: metadata summarising segmentation behaviour

    This is the *semantic layout* used by the reasoning layer to talk about
    "regions" and "surfaces" even though we are not yet attaching class labels.
    """
    sam_pipe = get_sam_pipe()
    img = Image.open(image_path).convert("RGB")

    outputs = sam_pipe(img)

    # HF pipeline sometimes wraps outputs; normalise to a flat list of masks
    if isinstance(outputs, list):
        masks_list: List[np.ndarray] = []
        scores_list: List[float] = []
        for out in outputs:
            if "masks" in out:
                masks_list.extend(list(out["masks"]))
            if "scores" in out:
                scores_list.extend([float(s) for s in out["scores"]])
    else:
        masks_list = list(outputs.get("masks", []))
        scores_list = [float(s) for s in outputs.get("scores", [])]

    # If no mask was produced, return an "empty" layout but keep the shape
    if len(masks_list) == 0:
        combined = np.zeros((img.height, img.width), dtype=np.uint8)
        combined_mask_pil = Image.fromarray(combined)
        mask_info = {
            "num_segments": 0,
            "mask_resolution": [img.height, img.width],
            "scores": [],
            "avg_score": 0.0,
        }
        return combined_mask_pil, mask_info

    # Fuse all SAM masks into a single label image (1..N modulo 255)
    combined = np.zeros((img.height, img.width), dtype=np.uint8)
    for idx, mask_np in enumerate(masks_list, start=1):
        mask_bool = mask_np.astype(bool)
        combined[mask_bool] = idx % 255

    combined_mask_pil = Image.fromarray(combined)

    mask_info = {
        "num_segments": len(masks_list),
        "mask_resolution": [combined_mask_pil.height, combined_mask_pil.width],
        "scores": scores_list,
        "avg_score": float(np.mean(scores_list)) if scores_list else 0.0,
    }

    # 🔹 Persist segmentation for qualitative analysis in experiments
    base, _ = os.path.splitext(image_path)
    sam_mask_path = f"{base}_sam_mask.png"
    combined_mask_pil.save(sam_mask_path)
    print(f"[SAM] Saved segmentation mask to: {sam_mask_path}")

    return combined_mask_pil, mask_info


# =====================================================
# 2. HUGGING FACE DEPTH-ESTIMATION (RELATIVE GEOMETRY)
#    → "Depth / Obstacle Proximity Submodule"
# =====================================================

_DEPTH_PIPE = None


def get_depth_pipe():
    """
    Load the depth-estimation pipeline.

    Research note:
    -------------
    This models the *continuous depth stream* in the proposed system:
    - On a real wearable, this would run continuously for obstacle alerts.
    - Here, we run it per-image as a prototype.
    """
    global _DEPTH_PIPE
    if _DEPTH_PIPE is None:
        _DEPTH_PIPE = pipeline(
            task="depth-estimation",
            model=DEPTH_MODEL_NAME,
            device="cpu",  # IMPORTANT: stable on macOS / laptops
        )
        print(f"[Depth] Loaded {DEPTH_MODEL_NAME} (depth-estimation, CPU)")
    return _DEPTH_PIPE


def run_depth_estimation(image_path: str) -> Tuple[np.ndarray, Image.Image]:
    """
    Run depth estimation on the given image.

    Returns:
      - depth_norm: (H, W) float32 array normalised to [0, 1]
      - depth_pil: raw depth map as a PIL.Image

    In the research narrative this is the source of:
      * free-space reasoning
      * obstacle distance cues ("near", "far", "in front of you")
    """
    depth_pipe = get_depth_pipe()

    img = Image.open(image_path).convert("RGB")
    out = depth_pipe(img)

    if isinstance(out, list):
        out = out[0]

    depth_pil: Image.Image = out["depth"]
    depth_np = np.array(depth_pil, dtype=np.float32)

    dmin, dmax = float(depth_np.min()), float(depth_np.max())
    if dmax > dmin:
        depth_norm = (depth_np - dmin) / (dmax - dmin)
    else:
        depth_norm = np.zeros_like(depth_np, dtype=np.float32)

    # 🔹 Persist depth map for debugging / user studies
    base, _ = os.path.splitext(image_path)
    depth_path = f"{base}_depth.png"
    depth_pil.save(depth_path)
    print(f"[Depth] Saved depth map to: {depth_path}")

    return depth_norm, depth_pil


def summarize_depth(depth_map: np.ndarray) -> Dict:
    """
    Compute simple statistics over the depth map.

    These are fed to the VLM as lightweight numeric context and can also
    support offline analysis (e.g., correlating depth distribution with
    success/failure cases in user trials).
    """
    return {
        "min": float(depth_map.min()),
        "max": float(depth_map.max()),
        "mean": float(depth_map.mean()),
        "std": float(depth_map.std()),
    }


# =====================================================
# 2.5. OBJECT DETECTION (YOLO / EdgeYOLO STUB)
#      → "Reference Detector for Research Comparison"
# =====================================================

_YOLO_MODEL = None


def get_yolo_model():
    """
    Lazy-load YOLO / EdgeYOLO as an optional reference detector.

    - If `ultralytics` is not installed or the weights cannot be loaded,
      this gracefully falls back to None and the rest of the pipeline
      continues to work.
    - In the thesis, this can be described as an *optional baseline*
      used for comparing geometry-aware VLM reasoning vs 2D detection.
    """
    global _YOLO_MODEL
    if _YOLO_MODEL is not None:
        return _YOLO_MODEL

    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError:
        print("[YOLO] ultralytics not installed; skipping detections.")
        _YOLO_MODEL = None
        return None

    try:
        # You can swap this to an edge-optimised variant (e.g., nano / quantised)
        _YOLO_MODEL = YOLO("yolov8n.pt")
        print("[YOLO] Loaded yolov8n as reference detector (optional).")
    except Exception as e:
        print(f"[YOLO] Failed to load YOLO model: {e}")
        _YOLO_MODEL = None

    return _YOLO_MODEL


def run_yolo_detections(image_path: str) -> List[Dict]:
    """
    Run YOLO on the input image and return a lightweight list of detections.

    Each detection is:
        {
          "label": str,
          "confidence": float,
          "bbox_xyxy": [x1, y1, x2, y2]
        }

    If YOLO is unavailable, returns an empty list.
    """
    model = get_yolo_model()
    if model is None:
        return []

    try:
        results = model(image_path, verbose=False)
    except Exception as e:
        print(f"[YOLO] Error during inference: {e}")
        return []

    if not results:
        return []

    dets: List[Dict] = []
    r = results[0]
    boxes = getattr(r, "boxes", None)
    if boxes is None:
        return dets

    names = getattr(r, "names", {}) or {}

    try:
        num_boxes = len(boxes)
    except TypeError:
        num_boxes = 0

    for i in range(num_boxes):
        cls_id = int(boxes.cls[i])
        label = names.get(cls_id, str(cls_id))
        conf = float(boxes.conf[i])
        bbox_xyxy = [float(x) for x in boxes.xyxy[i].tolist()]

        dets.append(
            {
                "label": label,
                "confidence": conf,
                "bbox_xyxy": bbox_xyxy,
            }
        )

    return dets


def log_yolo_vs_gemini(
    image_path: str,
    question: str,
    yolo_detections: List[Dict],
    gemini_answer: str,
) -> None:
    """
    Append a JSONL record comparing YOLO detections with Gemini's answer.

    This is purely for offline analysis / ablation:
      - How often does Gemini mention objects YOLO detects?
      - Are obstacles mentioned when detections cluster in front?
    """
    base_name = os.path.basename(image_path)
    image_id, _ = os.path.splitext(base_name)

    record = {
        "image": image_path,
        "image_id": image_id,
        "question": question,
        "yolo_detections": yolo_detections,
        "gemini_answer": gemini_answer,
    }

    log_dir = os.path.dirname(os.path.abspath(image_path)) or "."
    log_path = os.path.join(log_dir, "yolo_gemini_comparisons.jsonl")

    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[YOLO] Logged YOLO–Gemini comparison to: {log_path}")
    except Exception as e:
        print(f"[YOLO] Failed to log YOLO–Gemini comparison: {e}")


# =====================================================
# 3. GEMINI HELPERS
# =====================================================

def image_to_part(image_path: str) -> types.Part:
    """
    Wrap a disk image into a Gemini Part.
    """
    with open(image_path, "rb") as f:
        data = f.read()
    mime = "image/jpeg" if image_path.lower().endswith(("jpg", "jpeg")) else "image/png"
    # use keyword-only arguments (newer genai client API)
    return types.Part.from_bytes(data=data, mime_type=mime)


def pil_to_part(pil_img: Image.Image) -> types.Part:
    """
    Wrap an in-memory PIL image into a Gemini Part.
    """
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png")


# =====================================================
# 4. MULTIMODAL REASONING (GEMINI VLM)
#    → "Scene Understanding & Assistive Answering Submodule"
# =====================================================

def ask_gemini(
    rgb_path: str,
    depth_pil: Image.Image,
    sam_mask: Image.Image,
    depth_stats: Dict,
    mask_info: Dict,
    question: str,
    model_name: str = "gemini-2.5-flash",
) -> str:
    """
    Core reasoning call:

    Inputs:
      - RGB image: what the wearable camera sees
      - Depth map: relative geometry / obstacle proximity
      - Segmentation mask: region layout
      - JSON metadata: compact numeric summary of perception
      - Natural-language question from the user

    Output:
      - Natural-language answer from Gemini, written as a
        *wearable assistant speaking to the user* (no technical jargon).
    """
    client = genai.Client()

    rgb_part = image_to_part(rgb_path)
    depth_part = pil_to_part(depth_pil)
    mask_part = pil_to_part(sam_mask)

    metadata = json.dumps(
        {
            "depth_stats": depth_stats,
            "sam_segments": mask_info,
            "notes": (
                "Depth values are relative (monocular). "
                "Segmentation mask encodes object regions via integer labels."
            ),
        },
        indent=2,
    )

    # ------------------------------------------------------------------
    # Prompt: explicitly align with research goals
    #  - user-centric, glasses-mounted POV
    #  - depth-aware spatial answers
    #  - low hallucinations (prefer uncertainty over guessing)
    # ------------------------------------------------------------------
    prompt = f"""
You are an assistive scene-understanding AI running on a wearable device
mounted near the user's glasses.

You receive:
1. The live RGB camera view (what the user is seeing).
2. A depth map that encodes relative distance (0 = far, 1 = very near).
3. A segmentation label mask (different regions of the scene).
4. JSON metadata with some numeric statistics:

{metadata}

User question:
{question}

Your job is to help the user understand **what is around them** from their
perspective, with a focus on:
- what is directly in front of them,
- where obstacles or walkable paths are,
- how far important objects roughly are,
- and any safety-relevant information (things they might bump into, stairs,
  openings, walls, etc.).

Guidelines:
- Speak as if you are standing next to the user and both of you are looking
  at the same scene. Use phrases like "in front of you", "to your left/right".
- Use depth and segmentation cues to reason about distances and free space.
  For example, nearer/brighter depth plus a large contiguous region in the
  lower part of the image often indicates an obstacle directly ahead.
- Be concise and friendly. Prioritise practical, actionable info over
  long descriptions.
- If you are **not sure** about an object or cannot see something clearly,
  say that you are not sure instead of guessing. Do NOT invent objects.
- If the question is about safety ("any obstacle in front of me?",
  "can I walk forward?"), answer that first and be explicit.

Answer in simple, non-technical language as a helpful assistant.
"""

    resp = client.models.generate_content(
        model=model_name,
        contents=[rgb_part, depth_part, mask_part, prompt],
    )

    return resp.text


# =====================================================
# 5. FULL PIPELINE (PUBLIC ENTRYPOINT)
#    → This is used by GUI / CLI. **Do not change signature.**
# =====================================================

def process(image_path: str, question: str, model_name: str = "gemini-2.5-flash") -> str:
    """
    End-to-end pipeline used by both CLI and GUI.

    Research alignment:
    -------------------
    - Perception step:
        * SAM segmentation   → semantic layout / regions
        * Depth estimation    → obstacle proximity & free space
    - Reasoning step:
        * Gemini VLM fuses RGB + depth + segmentation + JSON metadata
          and answers the user's query from a first-person perspective.

    Voice input/output and continuous streaming (video) are added at
    higher layers; here we focus purely on single-frame multimodal reasoning.
    """
    # 1) Perception layer — SAM segmentation via HF pipeline
    sam_mask, mask_info = run_sam_segmentation(image_path)

    # 2) Perception layer — depth estimation via HF pipeline
    depth_map, depth_pil = run_depth_estimation(image_path)
    depth_stats = summarize_depth(depth_map)

    # 3) Multimodal reasoning layer — send everything to Gemini
    answer = ask_gemini(
        rgb_path=image_path,
        depth_pil=depth_pil,
        sam_mask=sam_mask,
        depth_stats=depth_stats,
        mask_info=mask_info,
        question=question,
        model_name=model_name,
    )

    # 4) Optional research-only: YOLO vs Gemini comparison log
    #    (Does not affect the returned answer; side-effect only.)
    try:
        yolo_detections = run_yolo_detections(image_path)
        if yolo_detections:
            log_yolo_vs_gemini(
                image_path=image_path,
                question=question,
                yolo_detections=yolo_detections,
                gemini_answer=answer,
            )
        else:
            print("[YOLO] No detections or YOLO unavailable; skipping log.")
    except Exception as e:
        print(f"[YOLO] Skipping YOLO–Gemini comparison due to error: {e}")

    return answer


# =====================================================
# 6. CLI ENTRYPOINT (EXPERIMENT DRIVER)
# =====================================================

def main():
    parser = argparse.ArgumentParser(
        description="Image → SAM (HF, CPU) + Depth (HF, CPU) → Gemini scene Q&A"
    )
    parser.add_argument("--image", required=True, help="Path to input RGB image")
    parser.add_argument("--question", required=True, help="Question about the scene")
    parser.add_argument(
        "--model",
        default="gemini-2.5-flash",
        help="Gemini model name (default: gemini-2.5-flash)",
    )
    args = parser.parse_args()

    if "GEMINI_API_KEY" not in os.environ and "GOOGLE_API_KEY" not in os.environ:
        raise RuntimeError("Set GEMINI_API_KEY or GOOGLE_API_KEY first.")

    answer = process(
        image_path=args.image,
        question=args.question,
        model_name=args.model,
    )

    print("\n===== GEMINI OUTPUT =====\n")
    print(answer)


if __name__ == "__main__":
    main()
