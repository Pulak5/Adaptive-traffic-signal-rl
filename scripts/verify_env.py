"""Verify SingleIntersectionEnv with Gymnasium's check_env and a random episode."""

from __future__ import annotations

import sys
from pathlib import Path

from gymnasium.utils.env_checker import check_env

# Ensure project root is on sys.path when invoked as `python scripts/verify_env.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.sumo_single_env import SingleIntersectionEnv


def main() -> None:
    """Validate SingleIntersectionEnv and run one full 3,600s random-policy episode."""
    env = SingleIntersectionEnv(
        sumocfg_path="nets/1x1/single.sumocfg",
        max_steps=3600,
        use_gui=False,
    )

    try:
        print("[1/2] Running gymnasium.utils.env_checker.check_env...")
        check_env(env, warn=True)
        print("check_env passed successfully.")

        print("[2/2] Running full 3,600s random-policy episode...")
        obs, info = env.reset(seed=42)
        _ = obs
        terminated = False
        truncated = False
        rl_steps = 0
        total_reward = 0.0

        while not (terminated or truncated):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            rl_steps += 1

        print("\nEpisode complete:")
        print(f"  RL Decision Steps : {rl_steps}")
        print(f"  Total Reward      : {total_reward:.4f}")
        print(f"  Final Info        : {info}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
