"""Asymmetric Actor-Critic neural networks for sensor-only autonomous Formula 1 racing."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from f1_racing_rl.config import RLConfig


def _orthogonal_init(module: nn.Module, gain: float = np.sqrt(2.0)) -> nn.Module:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0.0)
    return module


class SensorActor(nn.Module):
    """
    Ego-centric policy network pi_theta(a | o_sensor).
    STRICT INVARIANT: Receives ONLY the 53-D onboard sensor vector (LiDAR + ego vehicle state).
    """

    def __init__(
        self,
        obs_dim: int = 53,
        action_dim: int = 2,
        hidden_dims: Tuple[int, int] = (256, 256),
        init_log_std: float = -1.1,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        h1, h2 = hidden_dims
        self.backbone = nn.Sequential(
            _orthogonal_init(nn.Linear(obs_dim, h1)),
            nn.LayerNorm(h1),
            nn.SiLU(),
            _orthogonal_init(nn.Linear(h1, h2)),
            nn.LayerNorm(h2),
            nn.SiLU(),
            _orthogonal_init(nn.Linear(h2, 128)),
            nn.SiLU(),
        )
        self.mean_head = _orthogonal_init(nn.Linear(128, action_dim), gain=0.1)
        self.log_std = nn.Parameter(torch.full((action_dim,), init_log_std, dtype=torch.float32))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        assert obs.shape[-1] == self.obs_dim, (
            f"SensorActor expected obs_dim={self.obs_dim}, got {obs.shape[-1]}"
        )
        feat = self.backbone(obs)
        return torch.tanh(self.mean_head(feat))

    def get_dist(self, obs: torch.Tensor) -> Normal:
        mean = self.forward(obs)
        std = torch.exp(torch.clamp(self.log_std, -2.8, -0.25))
        return Normal(mean, std)


class PrivilegedCritic(nn.Module):
    """
    Training-only value network V_phi(o_sensor, o_priv).
    Discarded at test time; used solely to reduce variance of GAE advantages during PPO training.
    """

    def __init__(
        self,
        obs_dim: int = 53,
        priv_dim: int = 5,
        hidden_dims: Tuple[int, int] = (256, 256),
    ) -> None:
        super().__init__()
        in_dim = obs_dim + priv_dim
        h1, h2 = hidden_dims
        self.net = nn.Sequential(
            _orthogonal_init(nn.Linear(in_dim, h1)),
            nn.LayerNorm(h1),
            nn.SiLU(),
            _orthogonal_init(nn.Linear(h1, h2)),
            nn.LayerNorm(h2),
            nn.SiLU(),
            _orthogonal_init(nn.Linear(h2, 1), gain=1.0),
        )

    def forward(self, obs: torch.Tensor, priv: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, priv], dim=-1)
        return self.net(x).squeeze(-1)


class AsymmetricActorCritic(nn.Module):
    """Combined Asymmetric Actor-Critic container for PPO training and sensor-only deployment."""

    def __init__(self, cfg: RLConfig = RLConfig(), init_log_std: float = -1.1) -> None:
        super().__init__()
        self.cfg = cfg
        self.actor = SensorActor(
            obs_dim=cfg.obs_dim,
            action_dim=cfg.action_dim,
            hidden_dims=cfg.hidden_dims,
            init_log_std=init_log_std,
        )
        self.critic = PrivilegedCritic(
            obs_dim=cfg.obs_dim,
            priv_dim=cfg.priv_dim,
            hidden_dims=cfg.hidden_dims,
        )

    @torch.no_grad()
    def act_deterministic(self, obs: np.ndarray) -> np.ndarray:
        """Sensor-only deterministic inference for evaluation & live 2D racing simulation."""
        single = obs.ndim == 1
        obs_t = torch.as_tensor(obs, dtype=torch.float32)
        if single:
            obs_t = obs_t.unsqueeze(0)
        mean = self.actor.forward(obs_t)
        out = mean.cpu().numpy()
        return out[0] if single else out

    @torch.no_grad()
    def step_rollout(
        self, obs: np.ndarray, priv: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample stochastic training actions, log_probs, and privileged critic values."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32)
        priv_t = torch.as_tensor(priv, dtype=torch.float32)
        dist = self.actor.get_dist(obs_t)
        actions = dist.sample()
        log_probs = dist.log_prob(actions).sum(dim=-1)
        values = self.critic.forward(obs_t, priv_t)
        return (
            actions.cpu().numpy(),
            log_probs.cpu().numpy(),
            values.cpu().numpy(),
        )

    def evaluate_actions(
        self, obs_t: torch.Tensor, priv_t: torch.Tensor, actions_t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self.actor.get_dist(obs_t)
        log_probs = dist.log_prob(actions_t).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        values = self.critic.forward(obs_t, priv_t)
        return log_probs, entropy, values
