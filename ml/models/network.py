"""
network.py
Policy + Value Network for Sophia RL.

Architecture (AlphaZero-inspired, scaled down for accessibility):

Input:  (B, 19, 8, 8)  — see board_encoder.py for plane layout

Body:   ConvBlock → N × ResidualBlock

Policy head → softmax over 4672 move indices
Value head  → tanh scalar ∈ [-1, +1]
             +1 = current side wins, -1 = current side loses

Default: 10 residual blocks, 128 filters → ~3M parameters
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ml.utils.board_encoder import NUM_INPUT_PLANES, NUM_POLICY_OUTPUTS


class ConvBlock(nn.Module):
    """Conv → BatchNorm → ReLU"""
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, padding=kernel // 2, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)), inplace=True)


class ResidualBlock(nn.Module):
    """Two ConvBlocks with a skip connection."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = F.relu(out + residual, inplace=True)
        return out


class PolicyHead(nn.Module):
    """2 conv layers → flatten → FC → log-softmax."""
    def __init__(self, in_ch: int):
        super().__init__()
        self.conv  = nn.Conv2d(in_ch, 32, 1, bias=False)
        self.bn    = nn.BatchNorm2d(32)
        self.fc    = nn.Linear(32 * 8 * 8, NUM_POLICY_OUTPUTS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn(self.conv(x)), inplace=True)
        x = x.view(x.size(0), -1)
        return self.fc(x)  # raw logits — apply mask + softmax at inference


class ValueHead(nn.Module):
    """1 conv layer → flatten → two FCs → tanh."""
    def __init__(self, in_ch: int):
        super().__init__()
        self.conv  = nn.Conv2d(in_ch, 16, 1, bias=False)
        self.bn    = nn.BatchNorm2d(16)
        self.fc1   = nn.Linear(16 * 8 * 8, 128)
        self.fc2   = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn(self.conv(x)), inplace=True)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x), inplace=True)
        return torch.tanh(self.fc2(x)).squeeze(-1)  # (B,)


class SophiaNet(nn.Module):
    """
    Full policy + value network.

    Args:
        num_filters:   Number of channels in the residual body (default 128).
        num_res_blocks: Number of residual blocks (default 10).
    """
    def __init__(self, num_filters: int = 128, num_res_blocks: int = 10):
        super().__init__()
        self.stem = ConvBlock(NUM_INPUT_PLANES, num_filters, kernel=3)
        self.body = nn.Sequential(*[ResidualBlock(num_filters) for _ in range(num_res_blocks)])
        self.policy_head = PolicyHead(num_filters)
        self.value_head  = ValueHead(num_filters)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, 19, 8, 8) board tensor
        Returns:
            policy_logits: (B, NUM_POLICY_OUTPUTS) — raw (unnormalised)
            value:         (B,)                    — in [-1, +1]
        """
        x = self.stem(x)
        x = self.body(x)
        policy = self.policy_head(x)
        value  = self.value_head(x)
        return policy, value

    def predict(self, board_tensor: torch.Tensor, legal_mask: torch.Tensor) -> tuple[torch.Tensor, float]:
        """
        Single-position inference with legal move masking.

        Args:
            board_tensor: (19, 8, 8) or (1, 19, 8, 8)
            legal_mask:   (NUM_POLICY_OUTPUTS,) bool tensor
        Returns:
            move_probs: (NUM_POLICY_OUTPUTS,) masked softmax probabilities
            value:      float in [-1, +1]
        """
        self.eval()
        with torch.no_grad():
            if board_tensor.dim() == 3:
                board_tensor = board_tensor.unsqueeze(0)
            policy_logits, value = self(board_tensor)
            policy_logits = policy_logits.squeeze(0)

            # Mask illegal moves with -inf before softmax
            masked = policy_logits.clone()
            masked[~legal_mask] = float('-inf')
            move_probs = F.softmax(masked, dim=-1)

        return move_probs, value.item()

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(num_filters: int = 128, num_res_blocks: int = 10) -> SophiaNet:
    """Convenience constructor."""
    return SophiaNet(num_filters=num_filters, num_res_blocks=num_res_blocks)
