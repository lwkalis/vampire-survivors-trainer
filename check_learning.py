"""Check how the learner stores experience. Needs PyTorch, but no game."""

from pathlib import Path
import tempfile

import numpy as np

from dqn_policy import VisualDQN
from xp_reward import XPRewardTracker


def main() -> None:
    frames = [np.full((90, 160, 3), shade, np.uint8) for shade in (10, 60, 110, 160)]
    with tempfile.TemporaryDirectory() as folder:
        checkpoint = Path(folder) / "check.pt"
        first = VisualDQN(checkpoint, warmup=4, batch_size=2)
        state = first.reset(frames[0])
        for index, frame in enumerate(frames[1:]):
            following = first.advance(frame)
            first.observe(state, index % 2, index / 2, following, index == 2)
            state = following
        first.save(replay=True)

        second = VisualDQN(checkpoint, warmup=4, batch_size=2)
        second.save(replay=True)  # Must not erase memory that was never loaded.
        second._load_replay()
        assert len(second.replay) == 3, len(second.replay)
        for before, after in zip(first.replay, second.replay):
            assert np.array_equal(before.state, after.state)
            assert np.array_equal(before.next_state, after.next_state)
            assert (before.action, before.reward, before.done) == (
                after.action, after.reward, after.done)

    tracker = XPRewardTracker()
    tracker.update(0.2, 0.0)
    assert tracker.update(0.2, 0.0, alive=False).total <= -10.0
    print("learning checks passed")


if __name__ == "__main__":
    main()
