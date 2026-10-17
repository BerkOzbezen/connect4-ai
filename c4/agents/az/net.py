"""AlphaZero-lite policy/value network.

Input: ``board.to_planes()`` (2, 6, 7) plus an all-ones third plane (gives
the conv stack border/padding context). Body: a 3x3 conv stem + N residual
blocks (BatchNorm, ReLU). Two heads:
  - policy: 7 logits, one per column. Illegal columns are masked to
    probability 0 by the batch-evaluation helper, never by the network
    itself (it has no way to know legality from the raw planes alone
    without being explicitly told).
  - value: tanh scalar in [-1, 1], from the perspective of the player to
    move (same convention as everywhere else in this project).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from c4.board import HEIGHT, WIDTH, Board

N_INPUT_PLANES = 3


def boards_to_tensor(boards: Sequence[Board], device: torch.device, fast_io: bool = False) -> torch.Tensor:
    """One vectorized numpy array built in Python, then exactly one host-to-
    device transfer. With ``fast_io`` the source tensor is pinned first so
    the transfer can be issued as ``non_blocking=True`` (only matters, and
    only even applies, on CUDA)."""
    arr = np.zeros((len(boards), N_INPUT_PLANES, HEIGHT, WIDTH), dtype=np.float32)
    for i, b in enumerate(boards):
        arr[i, :2] = b.to_planes()
    arr[:, 2] = 1.0
    t = torch.from_numpy(arr)
    if fast_io and device.type == "cuda":
        t = t.pin_memory()
        return t.to(device, non_blocking=True)
    return t.to(device)


def legal_mask_tensor(boards: Sequence[Board], device: torch.device, fast_io: bool = False) -> torch.Tensor:
    mask = np.zeros((len(boards), WIDTH), dtype=bool)
    for i, b in enumerate(boards):
        for col in b.legal_moves():
            mask[i, col] = True
    t = torch.from_numpy(mask)
    if fast_io and device.type == "cuda":
        t = t.pin_memory()
        return t.to(device, non_blocking=True)
    return t.to(device)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + x)


class AZNet(nn.Module):
    def __init__(self, channels: int = 64, res_blocks: int = 5):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(N_INPUT_PLANES, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.blocks = nn.ModuleList([ResidualBlock(channels) for _ in range(res_blocks)])

        self.policy_conv = nn.Sequential(
            nn.Conv2d(channels, 2, 1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(),
        )
        self.policy_fc = nn.Linear(2 * HEIGHT * WIDTH, WIDTH)

        self.value_conv = nn.Sequential(
            nn.Conv2d(channels, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(),
        )
        self.value_fc1 = nn.Linear(HEIGHT * WIDTH, 32)
        self.value_fc2 = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        for block in self.blocks:
            h = block(h)

        p = self.policy_conv(h).flatten(1)
        policy_logits = self.policy_fc(p)

        v = self.value_conv(h).flatten(1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v)).squeeze(-1)
        return policy_logits, value


@torch.inference_mode()
def evaluate_boards(
    net: AZNet,
    boards: Sequence[Board],
    device: torch.device,
    use_amp: bool = False,
    fast_io: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched (policy_probs (N,7), value (N,)) for non-terminal boards.

    ``policy_probs`` is a legal-move-masked softmax (illegal columns get
    exactly 0 probability). Callers must never pass terminal boards -- MCTS
    uses the exact terminal result instead of ever querying the network.

    Does NOT call ``net.eval()`` itself -- this runs inside tight MCTS
    simulation loops (thousands of calls per game), and ``nn.Module.eval()``
    recurses into every submodule on every call, which measurably adds up.
    Callers must put the net in eval mode once beforehand.

    ``use_amp``: fp16 autocast on CUDA (no-op on CPU). ``fast_io``: pinned
    + non_blocking host<->device transfers (see boards_to_tensor).
    """
    if not boards:
        return torch.empty(0, WIDTH, device=device), torch.empty(0, device=device)
    x = boards_to_tensor(boards, device, fast_io=fast_io)
    mask = legal_mask_tensor(boards, device, fast_io=fast_io)
    if use_amp and device.type == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits, value = net(x)
    else:
        logits, value = net(x)
    logits = logits.float().masked_fill(~mask, float("-inf"))
    policy = torch.softmax(logits, dim=1)
    return policy, value.float()


def make_evaluator(net: AZNet, device: torch.device, use_amp: bool = False, fast_io: bool = False):
    """Adapt an AZNet to the plain-Python ``c4.agents.az.mcts.Evaluator``
    interface (list-of-lists policy, list of float values), decoupling
    mcts.py from torch entirely."""

    def evaluator(boards: Sequence[Board]) -> tuple[list[list[float]], list[float]]:
        policy, value = evaluate_boards(net, boards, device, use_amp=use_amp, fast_io=fast_io)
        if fast_io and device.type == "cuda":
            # Issue both device->host copies before blocking on either, then
            # sync once -- two independent .cpu() calls would each block in
            # turn (two sync points instead of one).
            policy_cpu = policy.to("cpu", non_blocking=True)
            value_cpu = value.to("cpu", non_blocking=True)
            torch.cuda.synchronize()
            return policy_cpu.tolist(), value_cpu.tolist()
        return policy.cpu().tolist(), value.cpu().tolist()

    return evaluator
