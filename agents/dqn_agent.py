"""Stable-Baselines3 DQN training and loading helpers."""

from __future__ import annotations

from pathlib import Path

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from envs.sumo_single_env import SingleIntersectionEnv


def train_dqn(
    route_file: str = "nets/1x1/uniform.rou.xml",
    sumocfg_path: str = "nets/1x1/single.sumocfg",
    total_timesteps: int = 150_000,
    seed: int = 42,
    save_path: str = "results/checkpoints/dqn_single.zip",
    monitor_path: str = "results/logs/dqn_monitor",
    tensorboard_log: str = "results/logs/tb_dqn",
) -> DQN:
    """Train a DQN agent on SingleIntersectionEnv and save the checkpoint."""
    Path(monitor_path).parent.mkdir(parents=True, exist_ok=True)
    Path(tensorboard_log).mkdir(parents=True, exist_ok=True)
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    base_env = SingleIntersectionEnv(
        sumocfg_path=sumocfg_path,
        route_file=route_file,
        use_libsumo=True,
    )
    env = Monitor(base_env, filename=monitor_path)

    try:
        model = DQN(
            policy="MlpPolicy",
            env=env,
            policy_kwargs=dict(net_arch=[128, 128]),
            learning_rate=1e-3,
            buffer_size=50_000,
            learning_starts=1_000,
            batch_size=64,
            gamma=0.99,
            target_update_interval=500,
            exploration_fraction=0.3,
            exploration_final_eps=0.05,
            tensorboard_log=tensorboard_log,
            device="cpu",
            seed=seed,
            verbose=1,
        )
        model.learn(total_timesteps=total_timesteps, progress_bar=False)
        model.save(str(out_path))
        return model
    finally:
        env.close()


def load_dqn(path: str | Path = "results/checkpoints/dqn_single.zip") -> DQN:
    """Load a trained Stable-Baselines3 DQN checkpoint."""
    return DQN.load(str(path))
