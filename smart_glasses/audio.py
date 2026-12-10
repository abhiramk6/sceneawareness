from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4


@dataclass(frozen=True)
class AudioMessage:
    audio_id: str
    wav_bytes: bytes
    path: Path


class JetsonAudioQueue:
    """Synthesize replies on the server and queue WAV audio for the Jetson."""

    def __init__(self, outbox_dir: Path) -> None:
        self._outbox_dir = outbox_dir
        self._outbox_dir.mkdir(parents=True, exist_ok=True)
        self._messages: deque[AudioMessage] = deque()
        for temporary_path in self._outbox_dir.glob("*.tmp"):
            temporary_path.unlink(missing_ok=True)
        for wav_path in sorted(self._outbox_dir.glob("*.wav")):
            self._messages.append(AudioMessage(wav_path.stem, wav_path.read_bytes(), wav_path))
        while len(self._messages) > 8:
            expired = self._messages.popleft()
            expired.path.unlink(missing_ok=True)
        self._lock = threading.Lock()
        self._last_device_poll = 0.0
        self._say = shutil.which("say")
        self._voice = os.getenv("JETSON_TTS_VOICE", "Aman")

    def enqueue(self, text: str) -> bool:
        if not self._say or not text.strip():
            return False
        with tempfile.TemporaryDirectory(prefix="sceneawareness-tts-") as temp_dir:
            wav_path = Path(temp_dir) / "answer.wav"
            subprocess.run(
                [
                    self._say,
                    "-v", self._voice,
                    "-o", str(wav_path),
                    "--file-format=WAVE",
                    "--data-format=LEI16@48000",
                    text,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=30,
            )
            wav_bytes = wav_path.read_bytes()
        if not wav_bytes.startswith(b"RIFF"):
            raise RuntimeError("Speech synthesizer did not create a WAV file")
        with self._lock:
            if len(self._messages) >= 8:
                expired = self._messages.popleft()
                expired.path.unlink(missing_ok=True)
            audio_id = uuid4().hex
            final_path = self._outbox_dir / (audio_id + ".wav")
            temporary_path = self._outbox_dir / (audio_id + ".tmp")
            temporary_path.write_bytes(wav_bytes)
            temporary_path.replace(final_path)
            self._messages.append(AudioMessage(audio_id, wav_bytes, final_path))
        return True

    def next_message(self) -> AudioMessage | None:
        with self._lock:
            self._last_device_poll = time.time()
            return self._messages[0] if self._messages else None

    def acknowledge(self, audio_id: str, played: bool) -> bool:
        with self._lock:
            if not self._messages or self._messages[0].audio_id != audio_id:
                return False
            if played:
                message = self._messages.popleft()
                message.path.unlink(missing_ok=True)
            return True

    def device_connected(self) -> bool:
        with self._lock:
            return time.time() - self._last_device_poll <= 15.0
