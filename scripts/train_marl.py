"""CLI entrypoint to train IPPO or MAPPO on MultiIntersectionEnv."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path when invoked as `python scripts/train_marl.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.marl_agent import MARLController
from envs.sumo_multi_env import MultiIntersectionEnv


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for MARL training."""
    parser = argparse.ArgumentParser(
        description="Train IPPO or MAPPO on 2x2 or 4x4 SUMO traffic grids."
    )
    parser.add_argument(
        "--grid",
        type=str,
        default="2x2",
        choices=["2x2", "4x4"],
        help="Grid topology to train on (default: 2x2).",
    )
    parser.add_argument(
        "--algo",
        type=str,
        required=True,
        choices=["ippo", "mappo"],
        help="MARL algorithm to train.",
    )
    parser.add_argument(
        "--route-file",
        type=str,
        default=None,
        help="Optional SUMO route file override (default: nets/{grid}/uniform_{grid}.rou.xml).",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=150000,
        help="Environment decision steps to train (default: 150000).",
    )
    parser.add_argument(
        "--switch-penalty",
        type=float,
        default=0.03,
        help="Local reward penalty on phase switch (default: 0.03).",
    )
    parser.add_argument(
        "--coop-lambda",
        type=float,
        default=0.25,
        help="Neighbor reward coupling weight in [0, 1] (default: 0.25).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="PyTorch device ('cpu' or 'cuda', default: 'cpu').",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=None,
        help="Checkpoint save path (default: results/checkpoints/{algo}_{grid}.pt).",
    )
    return parser.parse_args()


def main() -> None:
    """Train IPPO or MAPPO and save checkpoint + training CSV."""
    args = parse_args()

    sumocfg_path = f"nets/{args.grid}/grid_{args.grid}.sumocfg"
    route_file = args.route_file or f"nets/{args.grid}/uniform_{args.grid}.rou.xml"
    save_path = args.save_path or f"results/checkpoints/{args.algo}_{args.grid}.pt"
    log_csv = f"results/logs/{args.algo}_{args.grid}_train.csv"

    env = MultiIntersectionEnv(
        sumocfg_path=sumocfg_path,
        route_file=route_file,
        switch_penalty=args.switch_penalty,
        coop_lambda=args.coop_lambda,
    )

    start_time = time.perf_counter()
    try:
        controller = MARLController(
            algo=args.algo,
            obs_dim=env.obs_dim,
            act_dim=env.max_green_phases,
            num_agents=len(env.possible_agents),
            global_state_dim=env.global_state_dim,
            device=args.device,
            seed=args.seed,
        )
        controller.train(
            env=env,
            total_timesteps=args.timesteps,
            log_csv=log_csv,
            save_path=save_path,
        )
    finally:
        env.close()

    elapsed = time.perf_counter() - start_time
    print(f"\nTraining complete for '{args.algo}' on '{args.grid}' in {elapsed:.2f}s.")
    print(f"Saved model checkpoint to: {save_path}")
    print(f"Saved training log to: {log_csv}")


if __name__ == "__main__":
    main()
