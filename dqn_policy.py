"""Visual Deep Q-Network policy for the eight movement actions.

The policy learns from live screen frames and the existing shaped XP/survival
reward. PyTorch is an optional dependency so the heuristic controller remains
available without it.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import random
import zipfile

import cv2
import numpy as np

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - depends on optional install
    raise ImportError(
        "Deep learning mode requires PyTorch. Install it with "
        "`python -m pip install torch`."
    ) from exc


# A square around the player, as a share of the screen height. At 2560x1440
# one pixel covers about 10 screen pixels: enemies stay about 10 pixels wide
# and gems 3, while the HUD's outer edges and distant scenery are left out.
VIEW_HEIGHT = 0.9
FRAME_SIZE = 128
COLORS = 3
STACK_SIZE = 4
ACTION_COUNT = 8
# Keep the DQN's output index aligned with scene_policy.MOVES:
# up, down, left, right, then the four diagonals.
DQN_MOVE_INDICES = tuple(range(ACTION_COUNT))


def player_view(frame_bgr: np.ndarray, player_x: float = 0.50, player_y: float = 0.47) -> np.ndarray:
    """Crop the area around the player to a small color image, channels first."""
    height, width = frame_bgr.shape[:2]
    side = min(round(VIEW_HEIGHT * height), height, width)
    left = min(max(round(player_x * width - side / 2), 0), width - side)
    top = min(max(round(player_y * height - side / 2), 0), height - side)
    crop = frame_bgr[top:top + side, left:left + side, :3]
    small = cv2.resize(crop, (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(small.transpose(2, 0, 1))


class QNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(STACK_SIZE * COLORS, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
            nn.Flatten(),
        )
        # The extra input is the player's health, which is too small to see.
        self.head = nn.Sequential(nn.Linear(64 * 12 * 12 + 1, 512), nn.ReLU(),
                                  nn.Linear(512, ACTION_COUNT))

    def forward(self, images: torch.Tensor, health: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat((self.features(images), health[:, None]), dim=1))


@dataclass(frozen=True)
class State:
    """Recent views, oldest first. Neighboring states share the same arrays."""

    frames: tuple[np.ndarray, ...]
    health: float


@dataclass
class Transition:
    state: State
    action: int
    reward: float
    next_state: State
    done: bool


class DeathWatch:
    """Hold back moves made while the health bar is missing.

    The game shows normal play for three to four seconds after the character
    dies, so death is only confirmed later. Until then it is unknown whether
    these moves count. If Game Over follows, the first held move was the fatal
    one and the rest were made by a dead character.
    """

    def __init__(self, window_seconds: float = 4.0) -> None:
        self.window_seconds = window_seconds
        self._held: deque[tuple[float, Transition]] = deque()

    def clear(self) -> None:
        self._held.clear()

    def alive(self) -> list[Transition]:
        """The character is known to be alive, so every held move counts."""
        released = [transition for _, transition in self._held]
        self._held.clear()
        return released

    def add(self, transition: Transition, now: float, *, health_seen: bool) -> list[Transition]:
        """Record a finished move and return the moves that are safe to learn."""
        if health_seen:
            return [*self.alive(), transition]
        self._held.append((now, transition))
        released = []
        while now - self._held[0][0] > self.window_seconds:
            released.append(self._held.popleft()[1])
        return released

    def died(self, penalty: float) -> Transition | None:
        """Return the fatal move with the death penalty, or None if none is held."""
        if not self._held:
            return None
        fatal = self._held[0][1]
        self._held.clear()
        return Transition(fatal.state, fatal.action, fatal.reward - penalty,
                          fatal.next_state, True)


class VisualDQN:
    """DQN with frame stacking, replay, a target network, and checkpoints."""

    def __init__(
        self,
        checkpoint: Path,
        *,
        device: str | None = None,
        load_replay: bool = False,
        replay_capacity: int = 20_000,
        batch_size: int = 64,
        gamma: float = 0.99,
        learning_rate: float = 0.0001,
        warmup: int = 500,
        target_every: int = 250,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_steps: int = 15_000,
        explore_moves: tuple[int, int] = (3, 6),
        guided_share: float = 0.5,
        seed: int | None = None,
    ) -> None:
        # Without a seed, every restart explores differently.
        self.random = random.Random(seed)
        if seed is not None:
            torch.manual_seed(seed)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.checkpoint = checkpoint
        self.batch_size = batch_size
        self.gamma = gamma
        self.warmup = warmup
        self.target_every = target_every
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_steps = epsilon_steps
        self.explore_moves = explore_moves
        self.guided_share = guided_share
        self.steps = 0
        self.updates = 0
        self.frames: deque[np.ndarray] = deque(maxlen=STACK_SIZE)
        self.health = 1.0
        self._explore_left = 0
        self._explore_action: int | None = None  # None follows the guide.
        self.replay: deque[Transition] = deque(maxlen=replay_capacity)
        self.replay_path = checkpoint.with_suffix(".replay.npz")
        self._replay_loaded = False
        self.online = QNetwork().to(self.device)
        self.target = QNetwork().to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self._load_checkpoint()
        if load_replay:
            self._load_replay()

    @property
    def epsilon(self) -> float:
        fraction = min(self.steps / max(self.epsilon_steps, 1), 1.0)
        return self.epsilon_start + fraction * (self.epsilon_end - self.epsilon_start)

    def reset(self, view: np.ndarray, health: float | None = None) -> State:
        """Start a new sequence of views, as at the start of a run."""
        self.frames.clear()
        self.frames.extend([view] * STACK_SIZE)
        self.health = 1.0 if health is None else health
        self._explore_left = 0
        return State(tuple(self.frames), self.health)

    def advance(self, view: np.ndarray, health: float | None = None) -> State:
        """Add a view. A health bar that cannot be read keeps its last value."""
        self.frames.append(view)
        if health is not None:
            self.health = health
        return State(tuple(self.frames), self.health)

    def _tensors(self, states: list[State]) -> tuple[torch.Tensor, torch.Tensor]:
        images = torch.from_numpy(np.stack([np.concatenate(s.frames) for s in states]))
        health = torch.tensor([s.health for s in states], dtype=torch.float32)
        return images.to(self.device).float() / 255.0, health.to(self.device)

    def act(
        self, state: State, *, explore: bool = True, guide: Callable[[], int] | None = None,
    ) -> int:
        """Choose a move.

        Exploration lasts several moves, so it can escape a crowd or cross the
        room. Each stretch either holds one random direction or follows
        ``guide``, the screen-space dodge rules.
        """
        if explore:
            self.steps += 1
            if self._explore_left == 0:
                # Start stretches rarely enough that exploring moves, not
                # stretches, make up the epsilon share.
                epsilon, length = self.epsilon, sum(self.explore_moves) / 2
                if self.random.random() < epsilon / (epsilon + length * (1 - epsilon)):
                    self._explore_left = self.random.randint(*self.explore_moves)
                    guided = guide is not None and self.random.random() < self.guided_share
                    self._explore_action = None if guided else self.random.randrange(ACTION_COUNT)
            if self._explore_left:
                self._explore_left -= 1
                if self._explore_action is not None:
                    return self._explore_action
                if guide is not None:
                    return guide()
        with torch.no_grad():
            return int(self.online(*self._tensors([state])).argmax(dim=1).item())

    def remember(self, transition: Transition) -> None:
        self.replay.append(transition)

    def learn(self) -> float | None:
        """Run one learning update, once there is enough experience."""
        if len(self.replay) < max(self.batch_size, self.warmup):
            return None
        batch = self.random.sample(self.replay, self.batch_size)
        states = self._tensors([t.state for t in batch])
        next_states = self._tensors([t.next_state for t in batch])
        actions = torch.tensor([t.action for t in batch], device=self.device).long()
        rewards = torch.tensor([t.reward for t in batch], device=self.device).float()
        dones = torch.tensor([t.done for t in batch], device=self.device).float()

        chosen_q = self.online(*states).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            next_actions = self.online(*next_states).argmax(dim=1)
            next_q = self.target(*next_states).gather(1, next_actions[:, None]).squeeze(1)
            targets = rewards + self.gamma * next_q * (1.0 - dones)
        loss = nn.functional.smooth_l1_loss(chosen_q, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.target_every == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.detach().cpu())

    def save(self, *, replay: bool = False) -> None:
        self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.checkpoint.with_suffix(".tmp")
        torch.save({
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "steps": self.steps,
            "updates": self.updates,
        }, temporary)
        temporary.replace(self.checkpoint)
        if replay:
            self._save_replay()

    def _save_replay(self) -> None:
        # Without a load, saving would replace the stored memory with nothing.
        if not self._replay_loaded or not self.replay:
            return
        # Neighboring moves share views, so store each view once and refer to
        # it by position. Compressing a full memory would take too long.
        positions: dict[int, int] = {}
        views: list[np.ndarray] = []

        def position(view: np.ndarray) -> int:
            if id(view) not in positions:
                positions[id(view)] = len(views)
                views.append(view)
            return positions[id(view)]

        moves = list(self.replay)
        temporary = self.replay_path.with_name(self.replay_path.stem + ".tmp.npz")
        states = np.array([[position(v) for v in t.state.frames] for t in moves], dtype=np.int64)
        next_states = np.array([[position(v) for v in t.next_state.frames] for t in moves],
                               dtype=np.int64)
        np.savez(
            temporary,
            views=np.stack(views), states=states, next_states=next_states,
            health=np.array([(t.state.health, t.next_state.health) for t in moves],
                            dtype=np.float32),
            actions=np.array([t.action for t in moves], dtype=np.int64),
            rewards=np.array([t.reward for t in moves], dtype=np.float32),
            dones=np.array([t.done for t in moves], dtype=bool),
        )
        temporary.replace(self.replay_path)

    def _load_replay(self) -> None:
        self._replay_loaded = True
        if not self.replay_path.exists():
            return
        try:
            with np.load(self.replay_path) as saved:
                views, *columns = [saved[name] for name in
                                   ("views", "states", "next_states", "health",
                                    "actions", "rewards", "dones")]
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            print(f"deep-learning: could not load replay memory: {exc}", flush=True)
            return
        # Copies, so that forgotten moves free their views.
        shared = [view.copy() for view in views]
        for state, next_state, health, action, reward, done in zip(*columns):
            self.replay.append(Transition(
                State(tuple(shared[i] for i in state), float(health[0])),
                int(action), float(reward),
                State(tuple(shared[i] for i in next_state), float(health[1])), bool(done),
            ))

    def _load_checkpoint(self) -> None:
        if not self.checkpoint.exists():
            return
        saved = torch.load(self.checkpoint, map_location=self.device, weights_only=True)
        self.online.load_state_dict(saved["online"])
        self.target.load_state_dict(saved.get("target", saved["online"]))
        if "optimizer" in saved:
            self.optimizer.load_state_dict(saved["optimizer"])
        self.steps = int(saved.get("steps", 0))
        self.updates = int(saved.get("updates", 0))
