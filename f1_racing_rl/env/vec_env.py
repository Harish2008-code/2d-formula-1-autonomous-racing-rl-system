"""Lightweight synchronous vectorized F1 environment for fast local CPU multi-circuit RL training."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from f1_racing_rl.config import LidarConfig, PhysicsConfig, RLConfig, TEST_CIRCUIT_ID
from f1_racing_rl.env.f1_env import F1RacingEnv
from f1_racing_rl.env.track import Track2D


class VectorizedF1Env:
    """Steps N independent F1RacingEnv instances across the 21 training circuits with auto-reset."""

    def __init__(
        self,
        tracks: List[Track2D],
        num_envs: int = 16,
        physics_cfg: PhysicsConfig = PhysicsConfig(),
        lidar_cfg: LidarConfig = LidarConfig(),
        rl_cfg: RLConfig = RLConfig(),
        seed: int = 42,
    ) -> None:
        for tr in tracks:
            if tr.is_test or tr.circuit_id == TEST_CIRCUIT_ID:
                raise ValueError(
                    f"CRITICAL: Refusing to add test circuit '{tr.circuit_id}' to VectorizedF1Env!"
                )
        self.tracks = tracks
        self.num_envs = num_envs
        self.obs_dim = rl_cfg.obs_dim
        self.priv_dim = rl_cfg.priv_dim
        self.action_dim = rl_cfg.action_dim

        self.envs: List[F1RacingEnv] = [
            F1RacingEnv(
                tracks=tracks,
                physics_cfg=physics_cfg,
                lidar_cfg=lidar_cfg,
                rl_cfg=rl_cfg,
                random_start=True,
                domain_noise=True,
                max_laps=1,
                max_episode_steps=2600,
            )
            for _ in range(num_envs)
        ]
        self._base_seed = seed
        self._obs_buf = np.zeros((num_envs, self.obs_dim), dtype=np.float32)
        self._priv_buf = np.zeros((num_envs, self.priv_dim), dtype=np.float32)

    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        for i, env in enumerate(self.envs):
            t_idx = i % len(self.tracks)
            obs, info = env.reset(
                seed=self._base_seed + i * 997,
                options={"track_index": t_idx},
            )
            self._obs_buf[i] = obs
            self._priv_buf[i] = info["privileged_critic"]
        return self._obs_buf.copy(), self._priv_buf.copy()

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=np.float32)
        completed_episodes: List[Dict[str, Any]] = []

        for i, env in enumerate(self.envs):
            obs, rew, term, trunc, info = env.step(actions[i])
            done = term or trunc
            rewards[i] = rew
            dones[i] = 1.0 if done else 0.0

            if done:
                completed_episodes.append(
                    {
                        "circuit_id": info["circuit_id"],
                        "lap_completed": info["lap_completed"],
                        "crashed": info["crashed"],
                        "progress_ratio": info["progress_ratio"],
                        "lap_time_s": info["lap_time_s"],
                        "steps": env.steps,
                    }
                )
                obs, reset_info = env.reset()
                self._obs_buf[i] = obs
                self._priv_buf[i] = reset_info["privileged_critic"]
            else:
                self._obs_buf[i] = obs
                self._priv_buf[i] = info["privileged_critic"]

        return (
            self._obs_buf.copy(),
            self._priv_buf.copy(),
            rewards,
            dones,
            completed_episodes,
        )
