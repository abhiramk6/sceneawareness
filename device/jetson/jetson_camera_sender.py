#!/usr/bin/env python3
"""Capture JPEGs from a Jetson V4L2 camera and upload them to the app server."""
import os
import fcntl
import subprocess
import sys
import time

import requests


SERVER_URL = os.environ.get("SCENE_SERVER_URL", "http://127.0.0.1:8000").rstrip("/")
CAMERA_DEVICE = os.environ.get("CAMERA_DEVICE", "/dev/video2")
WIDTH = int(os.environ.get("CAPTURE_WIDTH", "640"))
HEIGHT = int(os.environ.get("CAPTURE_HEIGHT", "480"))
INTERVAL = max(0.5, float(os.environ.get("CAPTURE_INTERVAL", "6.0")))
JPEG_QUALITY = max(2, min(10, int(os.environ.get("JPEG_QUALITY", "5"))))
AUDIO_DEVICE = os.environ.get("AUDIO_DEVICE", "plughw:CARD=UC02,DEV=0")
AUDIO_POLL_INTERVAL = max(0.5, float(os.environ.get("AUDIO_POLL_INTERVAL", "1.0")))
AUDIO_RETRY_INTERVAL = max(1.0, float(os.environ.get("AUDIO_RETRY_INTERVAL", "5.0")))
AUDIO_LOCK = os.environ.get("AUDIO_LOCK", "/tmp/sceneawareness-audio-output.lock")
AUDIO_MIXER_CARD = os.environ.get("AUDIO_MIXER_CARD", "UC02")
AUDIO_MIXER_CONTROL = os.environ.get("AUDIO_MIXER_CONTROL", "PCM")
AUDIO_VOLUME = os.environ.get("AUDIO_VOLUME", "100%")


def capture_jpeg():
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "v4l2",
        "-input_format", "yuyv422", "-video_size", "{}x{}".format(WIDTH, HEIGHT),
        "-i", CAMERA_DEVICE, "-frames:v", "1", "-q:v", str(JPEG_QUALITY),
        "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
    ]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)
    if result.returncode or not result.stdout.startswith(b"\xff\xd8"):
        detail = result.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(detail or "ffmpeg did not return a JPEG frame")
    return result.stdout


def poll_and_play_audio(session):
    response = session.get(SERVER_URL + "/api/audio/next", timeout=5)
    if response.status_code == 204:
        return None
    response.raise_for_status()
    audio_id = response.headers.get("X-Audio-ID")
    if not audio_id:
        raise RuntimeError("Audio response did not include an audio ID")

    volume = subprocess.run(
        ["amixer", "-c", AUDIO_MIXER_CARD, "sset", AUDIO_MIXER_CONTROL, AUDIO_VOLUME, "unmute"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=5,
    )
    if volume.returncode:
        detail = volume.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError("Could not set headphone volume: {}".format(detail))

    with open(AUDIO_LOCK, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        playback = subprocess.run(
            ["aplay", "-D", AUDIO_DEVICE, "-"],
            input=response.content,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
        )
    played = playback.returncode == 0
    detail = playback.stderr.decode("utf-8", "replace").strip()
    try:
        session.post(
            SERVER_URL + "/api/audio/ack",
            json={"audio_id": audio_id, "played": played},
            timeout=5,
        ).raise_for_status()
    except requests.RequestException as exc:
        print("audio acknowledgement error: {}".format(exc), file=sys.stderr, flush=True)

    if played:
        print("played answer audio {} through {}".format(audio_id, AUDIO_DEVICE), flush=True)
    else:
        print("audio playback error: {}".format(detail or "aplay failed"), file=sys.stderr, flush=True)
    return played


def main():
    print("Sending {} camera frames to {}".format(CAMERA_DEVICE, SERVER_URL), flush=True)
    print("Capture size {}x{}, interval {:.1f}s".format(WIDTH, HEIGHT, INTERVAL), flush=True)
    print("Answer audio output: {} at maximum mixer volume".format(AUDIO_DEVICE), flush=True)
    try:
        subprocess.run(
            ["amixer", "-c", AUDIO_MIXER_CARD, "sset", AUDIO_MIXER_CONTROL, AUDIO_VOLUME, "unmute"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=5,
        )
        print("USB headphone mixer set to 100%", flush=True)
    except (OSError, subprocess.SubprocessError) as exc:
        print("headphone volume will be set when the USB output is available: {}".format(exc), file=sys.stderr, flush=True)
    session = requests.Session()
    endpoint = SERVER_URL + "/api/frame"
    sent = 0
    next_capture = 0.0
    next_audio_poll = 0.0
    while True:
        loop_started = time.monotonic()
        if loop_started >= next_capture:
            try:
                jpeg = capture_jpeg()
                response = session.post(
                    endpoint,
                    data=jpeg,
                    headers={"Content-Type": "image/jpeg"},
                    timeout=10,
                )
                response.raise_for_status()
                payload = response.json()
                sent += 1
                print("frame={} bytes={} uploaded={} total={}".format(
                    payload.get("frame_id", "?"), len(jpeg), SERVER_URL, sent
                ), flush=True)
            except (OSError, subprocess.SubprocessError, requests.RequestException, ValueError, RuntimeError) as exc:
                print("capture/upload error: {}".format(exc), file=sys.stderr, flush=True)
            next_capture = loop_started + INTERVAL

        if time.monotonic() >= next_audio_poll:
            try:
                played = poll_and_play_audio(session)
                pause = AUDIO_RETRY_INTERVAL if played is False else AUDIO_POLL_INTERVAL
            except (OSError, subprocess.SubprocessError, requests.RequestException, RuntimeError) as exc:
                print("audio poll error: {}".format(exc), file=sys.stderr, flush=True)
                pause = AUDIO_RETRY_INTERVAL
            next_audio_poll = time.monotonic() + pause

        until_capture = max(0.0, next_capture - time.monotonic())
        until_audio_poll = max(0.0, next_audio_poll - time.monotonic())
        time.sleep(min(until_capture, until_audio_poll, 0.25))


if __name__ == "__main__":
    main()
