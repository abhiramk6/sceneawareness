"""Fine-tune YOLOv8n on egocentric (Ego4D) frames using teacher pseudo-labels.

Data:    weikaih/ego4d-random-views-20k (MIT on Hugging Face; frames derive from Ego4D, check its own terms), shard 0.
Labels:  YOLOv8x (COCO) predictions, conf >= 0.35. These are pseudo-labels, NOT human annotation.
Split:   by video_uid so no video appears in both train and val.
Metric:  mAP of pretrained vs fine-tuned YOLOv8n on held-out frames, measured against the teacher pseudo-labels
         (agreement with the teacher on egocentric frames, not ground-truth accuracy).
"""
from __future__ import annotations

import io
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
SHARD = ROOT / "data/ego_raw/data/train-00000-of-00042.parquet"
OUT = ROOT / "data/ego_yolo"
TEACHER, STUDENT = "yolov8x.pt", ROOT / "yolov8n.pt"
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
DEVICE = sys.argv[2] if len(sys.argv) > 2 else "mps"


def build_dataset() -> None:
    table = pq.read_table(SHARD, columns=["image", "frame_id", "video_uid"]).to_pylist()
    videos = sorted({r["video_uid"] for r in table})
    random.Random(0).shuffle(videos)
    val_videos = set(videos[: max(1, int(0.2 * len(videos)))])
    teacher = YOLO(TEACHER)
    counts = {"train": 0, "val": 0, "boxes": 0}
    for r in table:
        split = "val" if r["video_uid"] in val_videos else "train"
        img_dir, lbl_dir = OUT / "images" / split, OUT / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        image = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
        image.thumbnail((640, 640))
        image.save(img_dir / f"{r['frame_id']}.jpg", quality=92)
        res = teacher.predict(image, conf=0.35, verbose=False, device=DEVICE)[0]
        lines = [f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, (x, y, w, h) in zip(res.boxes.cls.tolist(), res.boxes.xywhn.tolist())]
        (lbl_dir / f"{r['frame_id']}.txt").write_text("\n".join(lines))
        counts[split] += 1
        counts["boxes"] += len(lines)
    names = {i: n for i, n in teacher.names.items()}
    yaml = f"path: {OUT}\ntrain: images/train\nval: images/val\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in names.items())
    (OUT / "ego.yaml").write_text(yaml)
    (OUT / "split_counts.json").write_text(json.dumps({**counts, "val_videos": sorted(val_videos)}, indent=2))
    print("dataset", counts, flush=True)


def evaluate(weights: str, tag: str) -> dict:
    m = YOLO(weights).val(data=str(OUT / "ego.yaml"), imgsz=640, device=DEVICE, verbose=False, plots=True,
                          project=str(ROOT / "runs"), name=f"val_{tag}", exist_ok=True)
    return {"precision": float(m.box.mp), "recall": float(m.box.mr), "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map)}


if __name__ == "__main__":
    if not (OUT / "ego.yaml").exists():
        build_dataset()
    pre = evaluate(str(STUDENT), "pretrained")
    print("pretrained", pre, flush=True)
    YOLO(str(STUDENT)).train(data=str(OUT / "ego.yaml"), epochs=EPOCHS, imgsz=512, batch=8, device=DEVICE, workers=0,
                             project=str(ROOT / "runs"), name="ego_yolov8n", exist_ok=True, seed=0, plots=True)
    best = ROOT / "runs/ego_yolov8n/weights/best.pt"
    post = evaluate(str(best), "finetuned")
    print("finetuned", post, flush=True)
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "models/yolov8n_ego.pt").write_bytes(best.read_bytes())
    out = {"epochs": EPOCHS, "device": DEVICE, "teacher": TEACHER, "label_type": "pseudo-labels (teacher conf>=0.35)",
           "pretrained_yolov8n": pre, "finetuned_yolov8n_ego": post}
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs/yolo_ego_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
