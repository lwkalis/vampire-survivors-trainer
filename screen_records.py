"""Keep a run's last moments in memory and write them only when it ends."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import re

import cv2
import numpy as np

ROOT = Path(__file__).parent / "run-evidence"
KEPT_RUNS = 20
KEPT_SECONDS = 30.0
INTERVAL = 2.0
# Only files with this trainer's own naming are ever deleted.
_NAME = re.compile(r"(\d+\.\d\d)-(?:level-up|treasure|game-over|paused|play|waiting)\.jpg")


class RunRecorder:
    """Remember about the last 30 seconds of play as small compressed images."""

    def __init__(self) -> None:
        self._images: deque[tuple[float, str, bytes]] = deque()

    def add(self, frame: np.ndarray, elapsed: float, state: str) -> None:
        if (self._images and self._images[-1][1] == state
                and elapsed - self._images[-1][0] < INTERVAL):
            return
        height, width = frame.shape[:2]
        small = cv2.resize(frame, (1280, round(1280 * height / width)),
                           interpolation=cv2.INTER_AREA)
        encoded, data = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if encoded:
            self._images.append((elapsed, state, data.tobytes()))
        while self._images and elapsed - self._images[0][0] > KEPT_SECONDS:
            self._images.popleft()

    def clear(self) -> None:
        self._images.clear()

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for elapsed, state, data in self._images:
            (folder / f"{elapsed:06.2f}-{state}.jpg").write_bytes(data)
        self.clear()


def prune(root: Path = ROOT) -> None:
    """Keep the last moments of the newest runs and delete older run images."""
    runs: dict[Path, list[tuple[float, Path]]] = {}
    for path in root.glob("*/*/*.jpg"):
        match = _NAME.fullmatch(path.name)
        if match and not path.is_symlink():
            runs.setdefault(path.parent, []).append((float(match[1]), path))
    newest = sorted(runs, key=lambda folder: max(path.stat().st_mtime for _, path in runs[folder]),
                    reverse=True)
    for position, folder in enumerate(newest):
        end = max(elapsed for elapsed, _ in runs[folder])
        for elapsed, path in runs[folder]:
            if position >= KEPT_RUNS or end - elapsed > KEPT_SECONDS:
                path.unlink(missing_ok=True)
    for folder in (*root.glob("*/*"), *root.glob("*")):
        try:
            if folder.is_dir() and not folder.is_symlink():
                folder.rmdir()  # Only succeeds when empty.
        except OSError:
            pass
