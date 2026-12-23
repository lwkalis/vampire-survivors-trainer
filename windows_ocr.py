"""Keep one PowerShell OCR worker running and send it images to read."""

from __future__ import annotations

import atexit
import base64
import json
from pathlib import Path
import queue
import subprocess
import threading

import cv2
import numpy as np

SCRIPT = Path(__file__).with_name("windows_ocr.ps1")
START_TIMEOUT = 30.0
READ_TIMEOUT = 20.0

_worker: subprocess.Popen | None = None
_answers: queue.Queue[str] = queue.Queue()


def _collect(stream, answers: queue.Queue[str]) -> None:
    for line in stream:
        answers.put(line.strip())
    answers.put("")  # The worker exited.


def _start() -> subprocess.Popen:
    global _worker, _answers
    _answers = queue.Queue()
    _worker = subprocess.Popen(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(SCRIPT)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
        # Keep the dashboard's or terminal's Ctrl+C from killing the reader
        # while the trainer is still saving.
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
    )
    threading.Thread(target=_collect, args=(_worker.stdout, _answers), daemon=True).start()
    if _answers.get(timeout=START_TIMEOUT) != "ready":
        raise OSError("the OCR worker did not start")
    return _worker


def stop() -> None:
    global _worker
    if _worker is not None:
        _worker.kill()
        _worker = None


def recognize(image: np.ndarray) -> dict:
    """Return the OCR result for an image, or {"error": reason}.

    The image goes through the pipe, so reading the screen never writes to disk.
    """
    encoded, data = (cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                     if image.size else (False, None))
    if not encoded:
        return {"error": "OCR failed: the image could not be encoded"}
    try:
        worker = _worker if _worker is not None and _worker.poll() is None else _start()
        worker.stdin.write(base64.b64encode(data).decode("ascii") + "\n")
        worker.stdin.flush()
        answer = _answers.get(timeout=READ_TIMEOUT)
        parsed = json.loads(answer)
        if not isinstance(parsed, dict):
            raise ValueError("unexpected OCR answer")
        return parsed
    except (OSError, ValueError, queue.Empty) as exc:
        stop()  # A late answer must never be matched to the next image.
        return {"error": f"OCR failed: {exc or type(exc).__name__}"}


atexit.register(stop)
