"""Value network V(board) in [-1, 1], from the perspective of the player to
move (tanh output). Trained purely by self-play TD learning -- the solver is
never used for training, only for evaluation (see td_train.py / CLAUDE.md).

Two architectures, selected by ``arch`` in config:
  - "cnn" (default): a few 3x3 conv layers over the board + a small MLP head.
  - "linear": a single linear layer over hand-picked window/center features
    (the same features MinimaxAgent's hand-written eval uses), for ablation.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from c4.board import HEIGHT, WIDTH, Board, COLUMN_MASK, WINDOWS

N_INPUT_PLANES = 3  # mover stones, opponent stones, all-ones (border/padding context)
N_LINEAR_FEATURES = 18  # my_open2, my_open3, opp_open2, opp_open3, my_col[7], opp_col[7]


def boards_to_tensor(boards: Sequence[Board], device: torch.device) -> torch.Tensor:
    """(N, 3, HEIGHT, WIDTH) float32 tensor for the "cnn" architecture."""
    arr = np.zeros((len(boards), N_INPUT_PLANES, HEIGHT, WIDTH), dtype=np.float32)
    for i, b in enumerate(boards):
        arr[i, :2] = b.to_planes()
    arr[:, 2] = 1.0
    return torch.from_numpy(arr).to(device)


def _linear_features(board: Board) -> np.ndarray:
    me = board.position
    opp = board.mask ^ board.position

    my_open2 = my_open3 = opp_open2 = opp_open3 = 0
    for window in WINDOWS:
        my_count = (me & window).bit_count()
        opp_count = (opp & window).bit_count()
        if my_count and opp_count:
            continue
        if opp_count == 0:
            if my_count == 2:
                my_open2 += 1
            elif my_count == 3:
                my_open3 += 1
        elif my_count == 0:
            if opp_count == 2:
                opp_open2 += 1
            elif opp_count == 3:
                opp_open3 += 1

    my_cols = [(me & COLUMN_MASK[c]).bit_count() for c in range(WIDTH)]
    opp_cols = [(opp & COLUMN_MASK[c]).bit_count() for c in range(WIDTH)]

    feats = [my_open2, my_open3, opp_open2, opp_open3] + my_cols + opp_cols
    return np.array(feats, dtype=np.float32)


def boards_to_linear_features(boards: Sequence[Board], device: torch.device) -> torch.Tensor:
    """(N, N_LINEAR_FEATURES) float32 tensor for the "linear" architecture."""
    arr = np.stack([_linear_features(b) for b in boards], axis=0)
    return torch.from_numpy(arr).to(device)


class CNNValueNet(nn.Module):
    def __init__(self, channels: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(N_INPUT_PLANES, channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels * HEIGHT * WIDTH, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.head(x)
        return torch.tanh(x).squeeze(-1)

    def to_batch(self, boards: Sequence[Board], device: torch.device) -> torch.Tensor:
        return boards_to_tensor(boards, device)


class LinearValueNet(nn.Module):
    def __init__(self, n_features: int = N_LINEAR_FEATURES):
        super().__init__()
        self.linear = nn.Linear(n_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.linear(x)).squeeze(-1)

    def to_batch(self, boards: Sequence[Board], device: torch.device) -> torch.Tensor:
        return boards_to_linear_features(boards, device)


def build_net(arch: str) -> nn.Module:
    if arch == "cnn":
        return CNNValueNet()
    if arch == "linear":
        return LinearValueNet()
    raise ValueError(f"unknown arch: {arch!r}")


@torch.no_grad()
def evaluate_boards(net: nn.Module, boards: Sequence[Board], device: torch.device) -> torch.Tensor:
    """Batched V(board) for every board in ``boards``, no gradient."""
    if not boards:
        return torch.empty(0, device=device)
    net.eval()
    x = net.to_batch(boards, device)
    return net(x)
