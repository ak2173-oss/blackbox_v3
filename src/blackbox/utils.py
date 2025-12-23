import hashlib
import json
import logging
import os
import re
import threading
import time
from datetime import datetime
from typing import Any, Dict, Optional


LOGGER_NAME = "blackbox"


def get_logger() -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


def sha256_file(path: str) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def fingerprint(data: Dict[str, Any]) -> str:
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def utc_now() -> str:
    return datetime.utcnow().isoformat() + "Z"


def format_timestamp(seconds: float) -> str:
    if seconds < 0:
        seconds = 0
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"


def format_citation(start_seconds: float, end_seconds: float) -> str:
    return f"[{format_timestamp(start_seconds)}–{format_timestamp(end_seconds)}]"


def sanitize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def encode_details(details: Dict[str, Any]) -> str:
    return json.dumps(details, sort_keys=True)


class VRAMTracker:
    def __init__(self, poll_interval: float = 0.2) -> None:
        self.poll_interval = poll_interval
        self.peak_mb: Optional[float] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._handle = None
        self._pynvml = None

    def __enter__(self) -> "VRAMTracker":
        try:
            import pynvml

            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()
        except Exception:
            self._pynvml = None
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._pynvml:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass

    def _poll(self) -> None:
        if not self._pynvml or not self._handle:
            return
        while not self._stop_event.is_set():
            try:
                info = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                used_mb = info.used / (1024 * 1024)
                if self.peak_mb is None or used_mb > self.peak_mb:
                    self.peak_mb = used_mb
            except Exception:
                return
            time.sleep(self.poll_interval)


def maybe_vram_tracker() -> Optional[VRAMTracker]:
    try:
        import pynvml  # noqa: F401
    except Exception:
        return None
    return VRAMTracker()
