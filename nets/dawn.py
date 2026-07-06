from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


LOG_STD_MAX = 2.0
LOG_STD_MIN = -20.0


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Linear:
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class ResidualActor(nn.Module):
    """Lightweight Gaussian residual policy used by DAWN."""

    def __init__(
        self,
        input_dim: int,
        action_space,
        hidden_dim: int = 256,
        log_std_min: float = LOG_STD_MIN,
        log_std_max: float = LOG_STD_MAX,
    ):
        super().__init__()
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        action_dim = int(np.prod(action_space.shape))
        self.fc_mean = layer_init(nn.Linear(hidden_dim, action_dim), std=0.01)
        self.fc_logstd = layer_init(nn.Linear(hidden_dim, action_dim), std=0.01)

        high = torch.as_tensor(action_space.high, dtype=torch.float32)
        low = torch.as_tensor(action_space.low, dtype=torch.float32)
        self.register_buffer("action_scale", (high - low) / 2.0)
        self.register_buffer("action_bias", (high + low) / 2.0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.backbone(x)
        mean = self.fc_mean(x)
        log_std = self.fc_logstd(x)
        log_std = torch.tanh(log_std)
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (log_std + 1)
        return mean, log_std

    def get_eval_action(self, x: torch.Tensor) -> torch.Tensor:
        mean, _ = self(x)
        return torch.tanh(mean) * self.action_scale + self.action_bias

    def get_action(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self(x)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        mean_action = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_prob, mean_action


class LayerNormResidualBlock(nn.Module):
    """Post-norm residual MLP block for DAWN critics."""

    def __init__(self, hidden_dim: int = 256, expansion: int = 4):
        super().__init__()
        self.linear1 = nn.Linear(hidden_dim, hidden_dim * expansion)
        self.linear2 = nn.Linear(hidden_dim * expansion, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.relu(self.linear1(x))
        x = self.linear2(x)
        return self.norm(residual + x)


class LayerNormCritic(nn.Module):
    """DAWN critic with LayerNorm to restore sensitivity to residual actions."""

    def __init__(
        self,
        n_obs: int,
        n_act: int,
        hidden_dim: int = 512,
        num_blocks: int = 2,
        expansion: int = 4,
    ):
        super().__init__()
        self.embedder = nn.Sequential(
            nn.Linear(n_obs + n_act, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.blocks = nn.Sequential(
            *[
                LayerNormResidualBlock(hidden_dim=hidden_dim, expansion=expansion)
                for _ in range(num_blocks)
            ]
        )
        self.head_l1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.head_l2 = nn.Linear(hidden_dim, 1, bias=True)

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, actions], dim=1)
        x = self.embedder(x)
        x = self.blocks(x)
        x = self.head_l1(x)
        return self.head_l2(x)
