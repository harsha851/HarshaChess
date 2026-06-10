"""
replay_buffer.py
Ring-buffer that stores (position, policy_target, value_target) triples
collected during self-play games.

Each entry:
  fen:           str           — board FEN at this position
  policy_target: torch.Tensor  — (NUM_POLICY_OUTPUTS,) visit-count distribution
  value_target:  float         — game outcome from this side's perspective
                                  +1 = win, -1 = loss, 0 = draw

Usage:
    buf = ReplayBuffer(capacity=500_000)
    buf.push(fen, policy_target, value_target)
    batch = buf.sample(batch_size=512)
"""

import random
import torch
from collections import deque
from dataclasses import dataclass
from ml.utils.board_encoder import NUM_POLICY_OUTPUTS


@dataclass
class Experience:
    fen: str
    policy_target: torch.Tensor  # (NUM_POLICY_OUTPUTS,)
    value_target:  float


class ReplayBuffer:
    def __init__(self, capacity: int = 500_000):
        self.capacity = capacity
        self._buffer: deque[Experience] = deque(maxlen=capacity)

    def push(self, fen: str, policy_target: torch.Tensor, value_target: float) -> None:
        self._buffer.append(Experience(fen, policy_target.cpu(), float(value_target)))

    def push_game(self, game_history: list[tuple[str, torch.Tensor, float]]) -> None:
        """Push an entire game at once. game_history is a list of (fen, policy, value)."""
        for fen, policy, value in game_history:
            self.push(fen, policy, value)

    def sample(self, batch_size: int) -> tuple[list[str], torch.Tensor, torch.Tensor]:
        """
        Sample a random minibatch.
        Returns:
            fens:           list of FEN strings (length batch_size)
            policy_targets: (batch_size, NUM_POLICY_OUTPUTS)
            value_targets:  (batch_size,)
        """
        batch = random.sample(self._buffer, min(batch_size, len(self._buffer)))
        fens           = [e.fen for e in batch]
        policy_targets = torch.stack([e.policy_target for e in batch])
        value_targets  = torch.tensor([e.value_target for e in batch], dtype=torch.float32)
        return fens, policy_targets, value_targets

    def __len__(self) -> int:
        return len(self._buffer)

    @property
    def is_ready(self) -> bool:
        """True once we have at least one full batch of data."""
        return len(self._buffer) >= 512

    def save(self, path: str) -> None:
        """Persist buffer to disk."""
        torch.save(list(self._buffer), path)

    def load(self, path: str) -> None:
        """Restore buffer from disk."""
        entries = torch.load(path)
        self._buffer.extend(entries)
