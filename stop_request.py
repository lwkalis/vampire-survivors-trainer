"""Ask a running trainer to stop and save, on any operating system."""

from __future__ import annotations

from pathlib import Path

PATH = Path(__file__).parent / "data" / "stop-request"


def request() -> None:
    PATH.parent.mkdir(parents=True, exist_ok=True)
    PATH.touch()


def clear() -> None:
    PATH.unlink(missing_ok=True)


def check() -> None:
    """Stop the same way Ctrl+C does, so cleanup saves progress."""
    if PATH.exists():
        raise KeyboardInterrupt
