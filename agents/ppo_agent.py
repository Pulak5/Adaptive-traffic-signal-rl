"""Stable-Baselines3 PPO training and loading helpers."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from envs.sumo_single_env import SingleIntersectionEnv


def make_env(
    sumocfg_path: str,
    route_file: str | None,
    rank: int,
    seed: int = 42,
    monitor_dir: str | None = None,
) -> Callable[[], Monitor]:
    """Top-level picklable environment factory for SubprocVecEnv / DummyVecEnv."""

    def _init() -> Monitor:
        env = SingleIntersectionEnv(
            sumocfg_path=sumocfg_path,
            route_file=route_file,
            use_libsumo=True,
        )
        env.reset(seed=seed + rank)
        log_file = (
            str(Path(monitor_dir) / f"monitor_{rank}")
            if monitor_dir is not None
            else None
        )
        return Monitor(env, filename=log_file)

    return _init


def train_ppo(
    route_file: str = "nets/1x1/uniform.rou.xml",
    sumocfg_path: str = "nets/1x1/single.sumocfg",
    total_timesteps: int = 150_000,
    n_envs: int = 4,
    seed: int = 42,
    save_path: str = "results/checkpoints/ppo_single.zip",
    monitor_dir: str = "results/logs/ppo_monitor",
    tensorboard_log: str = "results/logs/tb_ppo",
) -> PPO:
    """Train a PPO agent on vectorized SingleIntersectionEnv workers."""
    Path(monitor_dir).mkdir(parents=True, exist_ok=True)
    Path(tensorboard_log).mkdir(parents=True, exist_ok=True)
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    env_fns = [
        make_env(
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
            policy_kwargs=dict(net_arch=[128, 128]),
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


def load_ppo(path: str | Path = "results/checkpoints/ppo_single.zip") -> PPO:
    """Load a trained Stable-Baselines3 PPO checkpoint."""
    return PPO.load(str(path))
