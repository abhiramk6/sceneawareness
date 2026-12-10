#!/usr/bin/env python3
"""Local D455 near-path warning: spoken alert plus a short double beep."""
import fcntl
import io
import math
import os
import shutil
import struct
import subprocess
import time
import wave

import numpy as np
import pyrealsense2 as rs


WIDTH = int(os.getenv("DEPTH_WIDTH", "640"))
HEIGHT = int(os.getenv("DEPTH_HEIGHT", "480"))
FPS = int(os.getenv("DEPTH_FPS", "30"))
WARN_METERS = float(os.getenv("DEPTH_WARN_METERS", "0.9"))
CLEAR_METERS = float(os.getenv("DEPTH_CLEAR_METERS", "1.2"))
AUDIO_DEVICE = os.getenv("AUDIO_DEVICE", "plughw:CARD=UC02,DEV=0")
BUILTIN_AUDIO_DEVICE = os.getenv("BUILTIN_AUDIO_DEVICE", "plughw:CARD=tegrasndt210ref,DEV=0")
AUDIO_LOCK = os.getenv("DEPTH_AUDIO_LOCK", "/tmp/sceneawareness-audio-output.lock")
ROI_TOP = float(os.getenv("DEPTH_ROI_TOP", "0.25"))
ROI_BOTTOM = float(os.getenv("DEPTH_ROI_BOTTOM", "0.80"))
ROI_LEFT = float(os.getenv("DEPTH_ROI_LEFT", "0.35"))
ROI_RIGHT = float(os.getenv("DEPTH_ROI_RIGHT", "0.65"))
MIN_VALID_PIXELS = int(os.getenv("DEPTH_MIN_VALID_PIXELS", "500"))
NEAR_RATIO = float(os.getenv("DEPTH_NEAR_RATIO", "0.04"))
CLEAR_RATIO = float(os.getenv("DEPTH_CLEAR_RATIO", "0.02"))
CONFIRM_FRAMES = int(os.getenv("DEPTH_CONFIRM_FRAMES", "3"))
CLEAR_FRAMES = int(os.getenv("DEPTH_CLEAR_FRAMES", "5"))
ALERT_INTERVAL = float(os.getenv("DEPTH_ALERT_INTERVAL", "5.0"))
REPORT_INTERVAL = float(os.getenv("DEPTH_REPORT_INTERVAL", "5.0"))


def make_double_beep():
    rate = 16000
    samples = []
    for frequency in (880, 660):
        samples.extend(int(8000 * math.sin(2 * math.pi * frequency * i / rate)) for i in range(int(rate * 0.14)))
        samples.extend([0] * int(rate * 0.09))
    payload = struct.pack("<" + "h" * len(samples), *samples)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(payload)
    return buffer.getvalue()


BEEP_WAV = make_double_beep()


def play_alert():
    with open(AUDIO_LOCK, "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        devices = (AUDIO_DEVICE, BUILTIN_AUDIO_DEVICE)
        if shutil.which("espeak-ng"):
            speech = subprocess.run(["espeak-ng", "--stdout", "Obstacle ahead. Please stop."],
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=5)
            if speech.returncode == 0 and speech.stdout:
                play_wav(speech.stdout, devices)
        return play_wav(BEEP_WAV, devices)


def play_wav(payload, devices):
    errors = []
    for device in devices:
        result = subprocess.run(["aplay", "-q", "-D", device], input=payload,
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=8)
        if result.returncode == 0:
            print("Warning audio output: {}".format(device), flush=True)
            return device
        errors.append("{}: {}".format(device, result.stderr.decode("utf-8", "replace").strip()))
    raise RuntimeError("No audio output available; {}".format("; ".join(errors)))


def monitor():
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
    profile = pipeline.start(config)
    scale = profile.get_device().first_depth_sensor().get_depth_scale()
    name = profile.get_device().get_info(rs.camera_info.name)
    print("On-device depth warning active: {} at {:.6f} m/unit; center threshold {:.1f} m".format(
        name, scale, WARN_METERS), flush=True)

    near_frames = 0
    clear_frames = 0
    alarm_active = False
    next_alert_at = 0.0
    last_report = 0.0
    try:
        while True:
            frames = pipeline.wait_for_frames(3000)
            depth_frame = frames.get_depth_frame()
            if not depth_frame:
                continue
            raw = np.asanyarray(depth_frame.get_data())
            y1, y2 = int(HEIGHT * ROI_TOP), int(HEIGHT * ROI_BOTTOM)
            x1, x2 = int(WIDTH * ROI_LEFT), int(WIDTH * ROI_RIGHT)
            values = raw[y1:y2, x1:x2]
            valid = values[values > 0].astype(np.float32) * scale
            if valid.size < MIN_VALID_PIXELS:
                near_frames = 0
                continue

            near_ratio = float(np.count_nonzero(valid < WARN_METERS)) / float(valid.size)
            p10 = float(np.percentile(valid, 10))
            is_close = near_ratio >= NEAR_RATIO and p10 <= WARN_METERS
            now = time.monotonic()

            if is_close:
                near_frames += 1
                clear_frames = 0
                if near_frames >= CONFIRM_FRAMES:
                    if not alarm_active:
                        print("Obstacle ahead: p10={:.2f}m, close-pixels={:.0f}%".format(
                            p10, near_ratio * 100), flush=True)
                    alarm_active = True
                    if now >= next_alert_at:
                        try:
                            play_alert()
                            print("Played obstacle voice alert and double beep", flush=True)
                            next_alert_at = now + ALERT_INTERVAL
                        except (OSError, subprocess.SubprocessError) as exc:
                            print("Warning audio failed: {}".format(exc), flush=True)
                            next_alert_at = now + ALERT_INTERVAL
                        except RuntimeError as exc:
                            print("Warning audio failed: {}".format(exc), flush=True)
                            next_alert_at = now + ALERT_INTERVAL
            else:
                near_frames = 0
                if alarm_active and p10 >= CLEAR_METERS and near_ratio < CLEAR_RATIO:
                    clear_frames += 1
                    if clear_frames >= CLEAR_FRAMES:
                        print("Forward path clear", flush=True)
                        alarm_active = False
                        clear_frames = 0
                        next_alert_at = 0.0
                else:
                    clear_frames = 0

            if now - last_report >= REPORT_INTERVAL:
                print("center depth p10={:.2f}m, below-threshold={:.0f}%".format(
                    p10, near_ratio * 100), flush=True)
                last_report = now
    finally:
        pipeline.stop()


if __name__ == "__main__":
    while True:
        try:
            monitor()
        except KeyboardInterrupt:
            break
        except Exception as exc:
            print("Depth monitor restarting after error: {}".format(exc), flush=True)
            time.sleep(3)
