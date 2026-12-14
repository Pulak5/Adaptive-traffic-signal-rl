"""Hybrid Spatial-1D-CNN + Macroscopic Telemetry PPO (DTSE-Hybrid-PPO)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from envs.sumo_dtse_env import DTSESingleIntersectionEnv


class DTSEHybridExtractor(BaseFeaturesExtractor):
    """Per-lane 1D spatial CNN over DTSE + macroscopic telemetry + phase."""

    def __init__(
        self,
        observation_space: gym.spaces.Box,
        num_lanes: int,
        num_cells: int = 15,
        features_dim: int = 128,
    ) -> None:
        super().__init__(observation_space, features_dim=features_dim)
        self.num_lanes = num_lanes
        self.num_cells = num_cells
        self.dtse_size = num_lanes * num_cells
        obs_dim = int(observation_space.shape[0])
        aux_dim = obs_dim - 2 * self.dtse_size

        self.spatial_conv = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 2, num_cells)
            conv_len = int(self.spatial_conv(dummy).numel())

        self.fc = nn.Sequential(
            nn.Linear(num_lanes * conv_len + aux_dim, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """Extract fused spatial-1D-CNN and macroscopic features."""
        bsz = observations.shape[0]
        pres = observations[:, : self.dtse_size].view(bsz, self.num_lanes, self.num_cells)
        spd = observations[:, self.dtse_size : 2 * self.dtse_size].view(
            bsz, self.num_lanes, self.num_cells
        )
        aux = observations[:, 2 * self.dtse_size :]

        # Merge batch and lane dims -> (B * num_lanes, 2, num_cells)
        stacked = torch.stack([pres, spd], dim=2).view(
            bsz * self.num_lanes, 2, self.num_cells
        )
        conv_out = self.spatial_conv(stacked).view(bsz, -1)
        return self.fc(torch.cat([conv_out, aux], dim=-1))


def make_dtse_env(
    sumocfg_path: str,
    route_file: str | None,
    rank: int,
    seed: int = 42,
    monitor_dir: str | None = None,
) -> Callable[[], Monitor]:
    """Top-level picklable factory for SubprocVecEnv DTSE workers."""

    def _init() -> Monitor:
        env = DTSESingleIntersectionEnv(
            sumocfg_path=sumocfg_path,
            route_file=route_file,
            reward_mode="fair_hybrid",
            use_libsumo=False,
        )
        env.reset(seed=seed + rank)
        log_file = (
            str(Path(monitor_dir) / f"monitor_{rank}")
            if monitor_dir is not None
            else None
        )
        return Monitor(env, filename=log_file)

    return _init


def train_dtse_ppo(
    route_file: str = "nets/1x1/uniform.rou.xml",
    sumocfg_path: str = "nets/1x1/single.sumocfg",
    total_timesteps: int = 150_000,
    n_envs: int = 4,
    seed: int = 42,
    save_path: str = "results/checkpoints/dtse_ppo_single.zip",
    monitor_dir: str = "results/logs/dtse_ppo_monitor",
    tensorboard_log: str = "results/logs/tb_dtse_ppo",
) -> PPO:
    """Train DTSE-Hybrid-PPO on vectorized DTSESingleIntersectionEnv workers."""
    Path(monitor_dir).mkdir(parents=True, exist_ok=True)
    Path(tensorboard_log).mkdir(parents=True, exist_ok=True)
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Probe dimensions cleanly without keeping SUMO open
    probe_env = DTSESingleIntersectionEnv(
        sumocfg_path=sumocfg_path,
        route_file=route_file,
        use_libsumo=False,
    )
    num_lanes = probe_env.num_lanes
    num_cells = probe_env.dtse.num_cells
    probe_env.close()

    env_fns = [
        make_dtse_env(
            sumocfg_path=sumocfg_path,
            route_file=route_file,
            rank=i,
            seed=seed,
            monitor_dir=monitor_dir,
        )
        for i in range(max(1, n_envs))
    ]
    vec_env: VecEnv = SubprocVecEnv(env_fns) if n_envs > 1 else DummyVecEnv(env_fns)

    try:
        model = PPO(
            policy="MlpPolicy",
            env=vec_env,
            policy_kwargs=dict(
                features_extractor_class=DTSEHybridExtractor,
                features_extractor_kwargs=dict(num_lanes=num_lanes, num_cells=num_cells),
                net_arch=[128, 128],
            ),
            n_steps=1024,
            batch_size=64,
            n_epochs=10,
            learning_rate=3e-4,
            gamma=0.99,
            clip_range=0.2,
            ent_coef=0.01,
            tensorboard_log=tensorboard_log,
            device="cpu",
            seed=seed,
            verbose=1,
        )
        model.learn(total_timesteps=total_timesteps, progress_bar=False)
        model.save(str(out_path))
        return model
    finally:
        vec_env.close()


def load_dtse_ppo(path: str | Path = "results/checkpoints/dtse_ppo_single.zip") -> PPO:
    """Load a trained DTSE-Hybrid-PPO checkpoint."""
    return PPO.load(str(path), device="cpu")
