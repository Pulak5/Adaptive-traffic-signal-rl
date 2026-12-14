"""Evaluate Fixed-Time, Max-Pressure, IPPO, and MAPPO on 2x2 or 4x4 grids."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure project root is on sys.path when invoked as `python scripts/evaluate_marl.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.marl_agent import MARLController
from agents.multi_baselines import MultiFixedTimePolicy, MultiMaxPressurePolicy
from envs.sumo_multi_env import MultiIntersectionEnv


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for multi-intersection evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate MARL and baseline controllers on 2x2 or 4x4 SUMO grids."
    )
    parser.add_argument(
        "--grid",
        type=str,
        default="2x2",
        choices=["2x2", "4x4"],
        help="Grid topology to evaluate (default: 2x2).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Evaluation random seed (default: 42).",
    )
    return parser.parse_args()


def _evaluate_policy(
    policy_name: str,
    policy: Any,
    sumocfg_path: str,
    route_file: str,
    seed: int = 42,
) -> dict[str, float | int]:
    """Run one deterministic 3,600s evaluation episode."""
    env = MultiIntersectionEnv(
        sumocfg_path=sumocfg_path,
        route_file=route_file,
        max_steps=3600,
    )
    try:
        obs_dict, _ = env.reset(seed=seed)
        if hasattr(policy, "reset"):
            policy.reset()
        done = False
        agent_order = list(env.possible_agents)

        while not done:
            if isinstance(policy, MARLController):
                actions = policy.predict(obs_dict, agent_order=agent_order, deterministic=True)
            else:
                actions = policy.predict(env)
            obs_dict, _, term_dict, trunc_dict, _ = env.step(actions)
            done = any(term_dict.values()) or any(trunc_dict.values())

        _ = policy_name
        return env.get_episode_kpis()
    finally:
        env.close()


def _plot_learning_curves(grid: str, logs_dir: Path, plots_dir: Path) -> None:
    """Plot IPPO and MAPPO training reward progression."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    specs = [
        ("IPPO", logs_dir / f"ippo_{grid}_train.csv", "#4C72B0"),
        ("MAPPO", logs_dir / f"mappo_{grid}_train.csv", "#C44E52"),
    ]

    for ax, (title, csv_path, color) in zip(axes, specs):
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            if not df.empty and "episode_reward" in df.columns:
                x = df["env_steps"] if "env_steps" in df.columns else df["episode"]
                y = df["episode_reward"].to_numpy(dtype=float)
                ax.plot(x, y, alpha=0.35, color=color, label="Episode")
                window = max(1, min(15, len(y) // 4))
                if window > 1:
                    rolling = pd.Series(y).rolling(window=window, min_periods=1).mean()
                    ax.plot(x, rolling, color=color, linewidth=2.2, label=f"MA({window})")
                ax.legend(frameon=False, fontsize=9)
        else:
            ax.text(0.5, 0.5, "No training log found", ha="center", va="center", transform=ax.transAxes)

        ax.set_title(f"{title} ({grid}) Learning Curve", fontsize=11, fontweight="bold")
        ax.set_xlabel("Environment Steps")
        ax.set_ylabel("Mean Agent Episode Reward")
        ax.grid(alpha=0.25, linestyle="--")

    fig.tight_layout()
    plots_dir.mkdir(parents=True, exist_ok=True)
    out_path = plots_dir / f"marl_{grid}_learning_curves.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved MARL learning curves plot to: {out_path}")


def _plot_benchmark(df: pd.DataFrame, grid: str, plots_dir: Path) -> None:
    """Plot grouped bar chart comparing controllers across Uniform and Rush Hour."""
    if df.empty:
        return

    scenarios = [s for s in ("Uniform", "Rush Hour") if s in df["Scenario"].unique()]
    agents = [
        a
        for a in ("Fixed-Time", "Max-Pressure", "IPPO", "MAPPO")
        if a in df["Agent"].unique()
    ]
    if not scenarios or not agents:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    metrics = [
        ("Avg Waiting Time (s)", "Average Waiting Time (s)"),
        ("Avg Queue Length (veh)", "Network Average Queue Length (veh)"),
    ]
    colors = ["#7f7f7f", "#4C72B0", "#55A868", "#C44E52"]

    x = np.arange(len(scenarios))
    width = 0.76 / len(agents)

    for ax, (col, ylabel) in zip(axes, metrics):
        for idx, agent in enumerate(agents):
            vals = []
            for scenario in scenarios:
                sub = df[(df["Scenario"] == scenario) & (df["Agent"] == agent)]
                vals.append(float(sub[col].iloc[0]) if not sub.empty else 0.0)
            offset = (idx - (len(agents) - 1) / 2.0) * width
            ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                label=agent,
                color=colors[idx % len(colors)],
            )
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel, fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.legend(frameon=False, fontsize=9)

    fig.suptitle(f"Multi-Intersection ({grid}) Benchmark Comparison", fontsize=13, fontweight="bold")
    fig.tight_layout()
    plots_dir.mkdir(parents=True, exist_ok=True)
    out_path = plots_dir / f"marl_{grid}_benchmark.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved MARL benchmark plot to: {out_path}")


def main() -> None:
    """Evaluate baselines and trained MARL checkpoints on the selected grid."""
    args = parse_args()
    grid = args.grid
    sumocfg_path = f"nets/{grid}/grid_{grid}.sumocfg"

    logs_dir = Path("results/logs")
    ckpt_dir = Path("results/checkpoints")
    plots_dir = Path("results/plots")
    logs_dir.mkdir(parents=True, exist_ok=True)

    policies: list[tuple[str, Any]] = [
        ("Fixed-Time", MultiFixedTimePolicy(green_duration=30, decision_interval=5)),
        ("Max-Pressure", MultiMaxPressurePolicy()),
    ]

    for label, algo in (("IPPO", "ippo"), ("MAPPO", "mappo")):
        ckpt_path = ckpt_dir / f"{algo}_{grid}.pt"
        if ckpt_path.exists():
            policies.append((label, MARLController.load(ckpt_path, device="cpu")))
        else:
            print(f"Warning: {ckpt_path} not found; skipping {label} evaluation.")

    scenarios = {
        "Uniform": f"nets/{grid}/uniform_{grid}.rou.xml",
        "Rush Hour": f"nets/{grid}/rush_hour_{grid}.rou.xml",
    }

    rows: list[dict[str, Any]] = []
    for scenario_name, route_file in scenarios.items():
        if not Path(route_file).exists():
            print(f"Warning: {route_file} not found; skipping {scenario_name}.")
            continue
        for policy_name, policy in policies:
            print(f"Evaluating {policy_name} on {grid} {scenario_name} ({route_file})...")
            kpis = _evaluate_policy(
                policy_name=policy_name,
                policy=policy,
                sumocfg_path=sumocfg_path,
                route_file=route_file,
                seed=args.seed,
            )
            rows.append(
                {
                    "Scenario": scenario_name,
                    "Agent": policy_name,
                    "Avg Waiting Time (s)": round(float(kpis["avg_waiting_time"]), 2),
                    "Avg Queue Length (veh)": round(float(kpis["avg_queue_length"]), 2),
                    "Total Throughput (veh)": int(kpis["total_throughput"]),
                    "Avg Travel Time (s)": round(float(kpis["avg_travel_time"]), 2),
                    "Phase Switches": round(float(kpis["phase_switches"]), 2),
                }
            )

    benchmark_df = pd.DataFrame(rows)
    out_csv = logs_dir / f"multi_intersection_{grid}_benchmark.csv"
    benchmark_df.to_csv(out_csv, index=False)

    print(f"\n=== Multi-Intersection ({grid}) Benchmark Summary ===")
    if benchmark_df.empty:
        print("No evaluation results found.")
    else:
        print(benchmark_df.to_string(index=False))
    print(f"\nSaved benchmark table to: {out_csv}")

    _plot_learning_curves(grid=grid, logs_dir=logs_dir, plots_dir=plots_dir)
    _plot_benchmark(df=benchmark_df, grid=grid, plots_dir=plots_dir)


if __name__ == "__main__":
    main()
