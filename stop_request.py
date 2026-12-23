"""Signals from the dashboard to a running trainer, on any operating system."""

from __future__ import annotations

from pathlib import Path
import time

PATH = Path(__file__).parent / "data" / "stop-request"
WATCHING_PATH = PATH.with_name("dashboard-open")


def request() -> None:
    PATH.parent.mkdir(parents=True, exist_ok=True)
    PATH.touch()


def clear() -> None:
    PATH.unlink(missing_ok=True)


def check() -> None:
    """Stop the same way Ctrl+C does, so cleanup saves progress."""
    if PATH.exists():
        raise KeyboardInterrupt


def mark_watching() -> None:
    """Record that somebody has the dashboard open."""
    try:
        if time.time() - WATCHING_PATH.stat().st_mtime < 5:
            return
    except OSError:
        pass
    WATCHING_PATH.parent.mkdir(parents=True, exist_ok=True)
    WATCHING_PATH.touch()


def is_watching() -> bool:
    try:
        return time.time() - WATCHING_PATH.stat().st_mtime < 15
    except OSError:
        return False
