"""Unified CLI entrypoint to train Tabular Q, DQN, or PPO on SingleIntersectionEnv."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path when invoked as `python scripts/train_single.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.dqn_agent import train_dqn
from agents.ppo_agent import train_ppo
from agents.tabular_q import TabularQAgent
from envs.sumo_single_env import SingleIntersectionEnv


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for single-intersection RL training."""
    parser = argparse.ArgumentParser(
        description="Train an RL traffic signal agent on SingleIntersectionEnv."
    )
    parser.add_argument(
        "--algo",
        type=str,
        required=True,
        choices=["tabular_q", "dqn", "ppo"],
        help="RL algorithm to train.",
    )
    parser.add_argument(
        "--route-file",
        type=str,
        default="nets/1x1/uniform.rou.xml",
        help="SUMO route file for training (default: nets/1x1/uniform.rou.xml).",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=150000,
        help="Total training timesteps for dqn/ppo (default: 150000).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=300,
        help="Total training episodes for tabular_q (default: 300).",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=4,
        help="Number of parallel environments for ppo (default: 4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=None,
        help="Optional model checkpoint output path override.",
    )
    return parser.parse_args()


def _default_save_path(algo: str) -> str:
    """Return the default checkpoint path for a given algorithm."""
    if algo == "tabular_q":
        return "results/checkpoints/tabular_q_single.npz"
    return f"results/checkpoints/{algo}_single.zip"


def main() -> None:
    """Train the selected RL algorithm and save the checkpoint."""
    args = parse_args()
    save_path = args.save_path or _default_save_path(args.algo)

    start_time = time.perf_counter()

    if args.algo == "tabular_q":
        env = SingleIntersectionEnv(
            sumocfg_path="nets/1x1/single.sumocfg",
            route_file=args.route_file,
        )
        try:
            num_lanes = len(env._incoming_lanes)
            num_actions = int(env.action_space.n)
            agent = TabularQAgent(
                num_lanes=num_lanes,
                num_actions=num_actions,
                max_lane_capacity=env.max_lane_capacity,
                seed=args.seed,
            )
            agent.train(env=env, episodes=args.episodes, log_csv="results/logs/tabular_q_train.csv")
            saved = agent.save(save_path)
            save_path = str(saved)
        finally:
            env.close()
    elif args.algo == "dqn":
        train_dqn(
            route_file=args.route_file,
            total_timesteps=args.timesteps,
            seed=args.seed,
            save_path=save_path,
        )
    elif args.algo == "ppo":
        train_ppo(
            route_file=args.route_file,
            total_timesteps=args.timesteps,
            n_envs=args.n_envs,
            seed=args.seed,
            save_path=save_path,
        )

    elapsed = time.perf_counter() - start_time
    print(f"\nTraining complete for '{args.algo}' in {elapsed:.2f}s.")
    print(f"Saved model checkpoint to: {save_path}")


if __name__ == "__main__":
    main()
