"""Check how the learner stores experience and explores. Needs PyTorch, but no game."""

from pathlib import Path
import os
import tempfile

import numpy as np
import torch

from dqn_policy import DeathWatch, State, Transition, VisualDQN, player_view
from screen_records import KEPT_RUNS, RunRecorder, prune
from upgrade_learner import UpgradeLearner, features
from upgrade_policy import _match_name
from xp_reward import XPRewardTracker


def same_state(first: State, second: State) -> bool:
    return (np.float32(first.health) == np.float32(second.health)
            and all(np.array_equal(a, b) for a, b in zip(first.frames, second.frames)))


def moves(count: int) -> list[Transition]:
    state = State((np.zeros((3, 128, 128), np.uint8),) * 4, 1.0)
    return [Transition(state, 0, float(index), state, False) for index in range(count)]


def check_replay_and_target() -> None:
    views = [player_view(np.full((90, 160, 3), shade, np.uint8)) for shade in (10, 60, 110, 160)]
    with tempfile.TemporaryDirectory() as folder:
        checkpoint = Path(folder) / "check.pt"
        first = VisualDQN(checkpoint, warmup=3, batch_size=2, target_every=2, load_replay=True)
        state = first.reset(views[0], 0.9)
        for index, view in enumerate(views[1:]):
            following = first.advance(view, None if index == 0 else 0.5)
            first.remember(Transition(state, index, index / 2, following, index == 2))
            state = following
        assert first.replay[0].next_state.health == 0.9  # Unreadable keeps the last value.

        def synced() -> bool:
            online, target = first.online.state_dict(), first.target.state_dict()
            return all(bool((online[name] == target[name]).all()) for name in online)

        assert first.learn() is not None and not synced()
        assert first.learn() is not None and synced()
        first.save(replay=True)

        second = VisualDQN(checkpoint, warmup=3, batch_size=2)
        assert second.updates == 2
        second.save(replay=True)  # Must not erase memory that was never loaded.
        third = VisualDQN(checkpoint, load_replay=True)
        assert len(third.replay) == 3, len(third.replay)
        for before, after in zip(first.replay, third.replay):
            assert same_state(before.state, after.state)
            assert same_state(before.next_state, after.next_state)
            assert (before.action, before.reward, before.done) == (
                after.action, after.reward, after.done)


def check_death() -> None:
    # Moves 0.3 s apart. The health bar disappears after the fourth.
    watch, learned = DeathWatch(), []
    for index, move in enumerate(moves(14)):
        learned += watch.add(move, index * 0.3, health_seen=index < 4)
    fatal = watch.died(10.0)
    assert [move.reward for move in learned] == [0, 1, 2, 3]
    assert fatal is not None and fatal.done and fatal.reward == 4 - 10
    assert watch.died(10.0) is None  # Later moves were made while dead.

    # A bar that comes back, or a menu, means the character lived.
    watch, learned = DeathWatch(), []
    for index, move in enumerate(moves(6)):
        learned += watch.add(move, index * 0.3, health_seen=index in (0, 3))
    learned += watch.alive()
    assert [move.reward for move in learned] == [0, 1, 2, 3, 4, 5]

    tracker = XPRewardTracker()
    tracker.update(0.2, 0.0)
    assert tracker.update(0.2, 0.0, alive=False).total <= -10.0


def check_exploration() -> None:
    with tempfile.TemporaryDirectory() as folder:
        dqn = VisualDQN(Path(folder) / "check.pt", device="cpu", seed=1, guided_share=0.0,
                        epsilon_start=0.5, epsilon_end=0.5)
        state = dqn.reset(player_view(np.zeros((90, 160, 3), np.uint8)))
        dqn.online = lambda *_: torch.zeros(1, 8)  # Its choice is not under test.
        exploring = 0
        for _ in range(4000):
            before = dqn._explore_left
            dqn.act(state)
            exploring += bool(before or dqn._explore_left)
        assert 0.45 < exploring / 4000 < 0.55, exploring / 4000

        dqn.epsilon_start = dqn.epsilon_end = 1.0
        dqn.guided_share = 1.0
        dqn.reset(state.frames[-1])
        assert {dqn.act(state, guide=lambda: 6) for _ in range(50)} == {6}


def check_upgrade_names() -> None:
    for expected, card in (
        ("Tiragisu", "Tiraj is\u00fc | New! | Revives once with 50% Health."),
        ("Pummarola", "Purru\u2022narola | Character recovers | 0.2 | HP | New! | evo: o,"),
        ("Santa Water", "Santa Water | Generates damaging zones. | New!"),
        ("Axe", "Axe | High damage, | high | Area | New! | scaling."),
        ("Ebony Wings", "Ebony | Bornbards in a | Wings | circling | New! | zone."),
        ("Gatti Amari", "Gatti Arnari | New! | Sunmons capricious projectiles. Might"),
        ("Garlic", "level : 2 | Base | Base | Garlic | Area up by 40%. | Damage up by 2."),
        (None, "Increase your Luck | for a chance to get 4 | choices."),
    ):
        assert _match_name(card.split(" | ")) == expected, (card, _match_name(card.split(" | ")))


def check_upgrade_learning() -> None:
    with tempfile.TemporaryDirectory() as folder:
        learner = UpgradeLearner(Path(folder), seed=1)
        offer = ["Spinach", "Bracer"]
        assert offer[learner.choose(offer, explore=False)] == "Spinach"  # Ranked higher at first.
        learner.undo_choice()
        assert learner.build == {"Garlic": 1} and not learner.choices

        # Runs with Bracer last much longer, so it must overtake Spinach.
        for number in range(20):
            learner.new_run()
            learner.choose([offer[number % 2]], seconds=20.0)
            learner.record_run({"seconds": 600.0 if number % 2 else 200.0})
        for current in (learner, UpgradeLearner(Path(folder))):  # Also after a restart.
            current.new_run()
            assert offer[current.choose(offer, explore=False)] == "Bracer"

        # A partner of an owned weapon counts as an evolution, and chests that
        # raised a level show up in the card text.
        assert "evolves:Garlic+Pummarola" in features("Pummarola", {"Garlic": 1})
        assert "evolves" not in features("Pummarola", {"Whip": 1})
        learner.new_run()
        learner.choose(["Garlic", None], ["Garlic | level : 5 | Base", "?"], explore=False)
        assert learner.build["Garlic"] in (4, 5)

    # Runs saved by older versions list only the picks.
    with tempfile.TemporaryDirectory() as folder:
        history = Path(folder) / "upgrade_history.jsonl"
        history.write_text('{"seconds": 200, "picks": ["Whip", "Unknown card slot 3", "Whip"]}\n'
                           'damaged\n{"seconds": 300, "picks": ["Armor"]}\n')
        assert len(UpgradeLearner(Path(folder)).runs) == 2


def check_screen_records() -> None:
    frame = np.zeros((90, 160, 3), np.uint8)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        recorder = RunRecorder()
        for tenth in range(1000):
            recorder.add(frame, tenth / 10, "play")
        assert not list(root.iterdir())  # Nothing is written during play.
        recorder.add(frame, 100.0, "game-over")
        recorder.save(root / "session" / "run-0")
        names = sorted(path.name for path in (root / "session" / "run-0").iterdir())
        assert names[0] >= "070.00" and names[-1] == "100.00-game-over.jpg" and len(names) <= 17

        for number in range(1, KEPT_RUNS + 3):  # Old style: a whole run, oldest first.
            run = root / "session" / f"run-{number}"
            run.mkdir()
            for elapsed in ("001.00", "199.00"):
                (run / f"{elapsed}-play.jpg").write_bytes(b"x")
                os.utime(run / f"{elapsed}-play.jpg", (number, number))
        (root / "session" / "run-1" / "my-photo.jpg").write_bytes(b"x")
        prune(root)
        left = {path.name for path in (root / "session").iterdir()}
        assert "run-0" in left and "run-2" not in left and len(left) == KEPT_RUNS + 1
        assert (root / "session" / "run-1" / "my-photo.jpg").exists()  # Not the trainer's file.
        assert [p.name for p in (root / "session" / "run-9").iterdir()] == ["199.00-play.jpg"]


def main() -> None:
    check_replay_and_target()
    check_death()
    check_exploration()
    check_upgrade_names()
    check_upgrade_learning()
    check_screen_records()
    print("learning checks passed")


if __name__ == "__main__":
    main()
