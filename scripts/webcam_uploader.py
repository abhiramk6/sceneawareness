#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time

import cv2
import requests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stream webcam frames to Smart Glasses server")
    parser.add_argument("--server", default="http://127.0.0.1:8000", help="Server base URL")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    parser.add_argument("--fps", type=float, default=8.0, help="Upload FPS")
    parser.add_argument("--jpeg-quality", type=int, default=70, help="JPEG quality (1-95)")
    parser.add_argument("--width", type=int, default=640, help="Capture width")
    parser.add_argument("--height", type=int, default=480, help="Capture height")
    parser.add_argument("--show", action="store_true", help="Show local preview window")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    interval = 1.0 / max(1.0, args.fps)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera index {args.camera}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    print(f"Streaming webcam to {args.server}/api/frame at ~{args.fps:.1f} FPS")
    print("Press Ctrl+C to stop.")

    sent = 0
    started = time.time()

    try:
        while True:
            loop_start = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                continue

            ok, encoded = cv2.imencode(
                ".jpg",
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(args.jpeg_quality)],
            )
            if not ok:
                continue

            try:
                response = requests.post(
                    f"{args.server.rstrip('/')}/api/frame",
                    data=encoded.tobytes(),
                    headers={"Content-Type": "image/jpeg"},
                    timeout=2,
                )
                if response.ok:
                    sent += 1
                else:
                    print(f"Upload error {response.status_code}: {response.text[:120]}")
            except requests.RequestException as exc:
                print(f"Network error: {exc}")

            if args.show:
                cv2.imshow("Webcam Uploader", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            elapsed = time.perf_counter() - loop_start
            time.sleep(max(0.0, interval - elapsed))

            runtime = max(1e-6, time.time() - started)
            if sent and sent % 25 == 0:
                print(f"sent={sent} avg_fps={sent / runtime:.2f}")
    finally:
        cap.release()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
