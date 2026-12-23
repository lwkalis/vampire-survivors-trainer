"""Report whether this machine is ready to train, and how fast it can decide.

Start a run in Vampire Survivors, then run this script and click the game
within five seconds. It only reads the screen; it sends no keys or clicks.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import time

import cv2
import numpy as np

from game_bridge import VampireSurvivorsBridge
from scene_policy import gameplay_hud_visible
from upgrade_policy import read_gold_count, read_kill_count, read_screen_text
from xp_reward import level_up_visible, treasure_overlay_candidate, xp_bar_fill


def timed(action, repeats: int = 5) -> tuple[float, object]:
    """Return the median duration in milliseconds and the last result."""
    durations, result = [], None
    for _ in range(repeats):
        started = time.perf_counter()
        result = action()
        durations.append(1000 * (time.perf_counter() - started))
    return float(np.median(durations)), result


def main() -> None:
    bridge = VampireSurvivorsBridge()
    print("Click the game window now; reading the screen in 5 seconds.", flush=True)
    bridge.activate()
    time.sleep(5)

    capture_ms, frame = timed(bridge.capture, 20)
    height, width = frame.shape[:2]
    print(f"game window: {width}x{height}, foreground={bridge.is_foreground()}")
    print(f"screen capture: {capture_ms:.0f} ms")
    print(f"gameplay HUD seen: {gameplay_hud_visible(frame)}; "
          f"level-up screen seen: {level_up_visible(frame)}; XP bar: {xp_bar_fill(frame):.2f}")
    checks_ms, _ = timed(lambda: (level_up_visible(frame), treasure_overlay_candidate(frame),
                                  gameplay_hud_visible(frame), xp_bar_fill(frame)))
    print(f"screen checks: {checks_ms:.0f} ms")

    read_screen_text(frame)  # The first read also starts the OCR worker.
    kill_ms, kills = timed(lambda: read_kill_count(frame))
    gold_ms, gold = timed(lambda: read_gold_count(frame))
    full_ms, _ = timed(lambda: read_screen_text(frame), 3)
    print(f"kill counter read: {kill_ms:.0f} ms, value={kills}")
    print(f"gold counter read: {gold_ms:.0f} ms, value={gold}")
    print(f"full-screen text read: {full_ms:.0f} ms")

    screenshot = Path(__file__).parent / "data" / "setup-check.png"
    screenshot.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(screenshot), frame)
    print(f"screenshot saved: {screenshot}")

    try:
        import torch
        from dqn_policy import Transition, VisualDQN, player_view
    except ImportError as exc:
        print(f"PyTorch: not available ({exc})")
        return
    print(f"PyTorch {torch.__version__}; GPU: "
          f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (using CPU)'}")
    with tempfile.TemporaryDirectory() as folder:
        # A throwaway network, so the real checkpoint is never touched.
        dqn = VisualDQN(Path(folder) / "check.pt", warmup=64)
        view = player_view(frame)
        state = dqn.reset(view)
        for _ in range(64):
            dqn.remember(Transition(state, 0, 0.0, state, False))
        view_ms, _ = timed(lambda: player_view(frame), 20)
        act_ms, _ = timed(lambda: dqn.act(state, explore=False), 20)
        train_ms, _ = timed(lambda: dqn.learn(), 20)
    print(f"choosing a move: {act_ms:.1f} ms; one learning update: {train_ms:.1f} ms")

    # The trainer learns once per move, reads both counters once a second,
    # and then waits out the action period (0.24 s by default).
    work_ms = capture_ms + checks_ms + view_ms + act_ms + train_ms
    per_second = 1000 / (work_ms + 240)
    per_second_with_reads = per_second * max(0.0, 1 - (kill_ms + gold_ms) / 1000)
    print(f"estimated decisions per second: {per_second_with_reads:.1f}")


if __name__ == "__main__":
    main()
