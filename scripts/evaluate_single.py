"""Evaluate trained RL agents against Fixed-Time and Max-Pressure baselines."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure project root is on sys.path when invoked as `python scripts/evaluate_single.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.dqn_agent import load_dqn
from agents.ppo_agent import load_ppo
from agents.tabular_q import TabularQAgent
from envs.sumo_single_env import SingleIntersectionEnv

SCENARIOS: dict[str, str] = {
    "Uniform": "nets/1x1/uniform.rou.xml",
    "Rush Hour": "nets/1x1/rush_hour.rou.xml",
    "Bursty": "nets/1x1/bursty.rou.xml",
}

SCENARIO_SLUGS: dict[str, str] = {
    "Uniform": "uniform",
    "Rush Hour": "rush_hour",
    "Bursty": "bursty",
}


def _evaluate_rl_agent(
    agent_name: str,
    model: Any,
    route_file: str,
    seed: int = 42,
) -> dict[str, float | int]:
    """Run one deterministic 3,600s evaluation episode for an RL agent."""
    env = SingleIntersectionEnv(
        sumocfg_path="nets/1x1/single.sumocfg",
        route_file=route_file,
        max_steps=3600,
        use_gui=False,
        use_libsumo=True,
    )
    try:
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            if agent_name == "Tabular Q":
                action = model.predict(obs, deterministic=True)
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(int(action))
            done = bool(terminated or truncated)
        return env.get_episode_kpis()
    finally:
        env.close()


def _load_baseline_summary(
    logs_dir: Path,
    prefix: str,
    scenario_slug: str,
) -> dict[str, float | int] | None:
    """Load baseline summary KPIs from results/logs/ if available."""
    candidates = [logs_dir / f"{prefix}_{scenario_slug}_summary.csv"]
    if scenario_slug == "uniform":
        candidates.append(logs_dir / f"{prefix}_baseline_summary.csv")

    for summary_path in candidates:
        if summary_path.exists():
            df = pd.read_csv(summary_path)
            if not df.empty:
                row = df.iloc[0].to_dict()
                return {
                    "avg_waiting_time": float(row["avg_waiting_time"]),
                    "avg_queue_length": float(row["avg_queue_length"]),
                    "total_throughput": int(row["total_throughput"]),
                    "avg_travel_time": float(row["avg_travel_time"]),
                    "phase_switches": int(row["phase_switches"]),
                }
    return None


def _plot_learning_curves(logs_dir: Path, plots_dir: Path) -> None:
    """Plot training reward progression for Tabular Q, DQN, and PPO."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=False)
    specs = [
        ("Tabular Q", logs_dir / "tabular_q_train.csv", "tabular_q"),
        ("DQN", logs_dir / "dqn_monitor.monitor.csv", "sb3"),
        ("PPO", logs_dir / "ppo_monitor", "sb3_dir"),
    ]

    for ax, (title, path, kind) in zip(axes, specs):
        rewards: np.ndarray | None = None
        if kind == "tabular_q" and path.exists():
            df = pd.read_csv(path)
            if "episode_reward" in df.columns:
                rewards = df["episode_reward"].to_numpy(dtype=float)
        elif kind == "sb3" and path.exists():
            df = pd.read_csv(path, comment="#")
            if "r" in df.columns:
                rewards = df["r"].to_numpy(dtype=float)
        elif kind == "sb3_dir" and path.exists():
            monitor_files = sorted(path.glob("*.monitor.csv"))
            dfs = [pd.read_csv(f, comment="#") for f in monitor_files]
            if dfs:
                merged = pd.concat(dfs, ignore_index=True)
                if "r" in merged.columns:
                    rewards = merged["r"].to_numpy(dtype=float)

        if rewards is not None and len(rewards) > 0:
            episodes = np.arange(1, len(rewards) + 1)
            ax.plot(episodes, rewards, alpha=0.35, color="#4C72B0", label="Episode")
            window = max(1, min(20, len(rewards) // 5))
            if window > 1:
                rolling = pd.Series(rewards).rolling(window=window, min_periods=1).mean()
                ax.plot(episodes, rolling, color="#DD8452", linewidth=2.0, label=f"MA({window})")
            ax.legend(frameon=False, fontsize=9)
        else:
            ax.text(0.5, 0.5, "No training log found", ha="center", va="center", transform=ax.transAxes)

        ax.set_title(f"{title} Learning Curve", fontsize=11, fontweight="bold")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Episode Reward")
        ax.grid(alpha=0.25, linestyle="--")

    fig.tight_layout()
    plots_dir.mkdir(parents=True, exist_ok=True)
    out_file = plots_dir / "single_learning_curves.png"
    fig.savefig(out_file, dpi=200)
    plt.close(fig)
    print(f"Saved learning curves plot to: {out_file}")


def _plot_benchmark_comparison(df: pd.DataFrame, plots_dir: Path) -> None:
    """Plot grouped bar chart of Avg Waiting Time and Avg Queue Length."""
    if df.empty:
        return

    scenario_order = [s for s in SCENARIOS if s in df["Scenario"].unique()]
    agent_order = [
        a
        for a in ["Fixed-Time", "Max-Pressure", "Tabular Q", "DQN", "PPO"]
        if a in df["Agent"].unique()
    ]
    if not scenario_order or not agent_order:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    metrics = [
        ("Avg Waiting Time (s)", "Average Waiting Time (s)"),
        ("Avg Queue Length (veh)", "Average Queue Length (veh)"),
    ]
    colors = ["#7f7f7f", "#4C72B0", "#55A868", "#C44E52", "#8172B3"]

    x = np.arange(len(scenario_order))
    width = 0.78 / len(agent_order)

    for ax, (col, ylabel) in zip(axes, metrics):
        for idx, agent in enumerate(agent_order):
            vals = []
            for scenario in scenario_order:
                sub = df[(df["Scenario"] == scenario) & (df["Agent"] == agent)]
                vals.append(float(sub[col].iloc[0]) if not sub.empty else 0.0)
            offset = (idx - (len(agent_order) - 1) / 2.0) * width
            ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                label=agent,
                color=colors[idx % len(colors)],
            )

        ax.set_xticks(x)
        ax.set_xticklabels(scenario_order)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel, fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.legend(frameon=False, fontsize=9)

    fig.suptitle("Single Intersection (1x1) Benchmark Comparison", fontsize=13, fontweight="bold")
    fig.tight_layout()
    plots_dir.mkdir(parents=True, exist_ok=True)
    out_file = plots_dir / "single_benchmark_comparison.png"
    fig.savefig(out_file, dpi=200)
    plt.close(fig)
    print(f"Saved benchmark comparison plot to: {out_file}")


def main() -> None:
    """Run deterministic evaluation across all scenarios and generate benchmark outputs."""
    logs_dir = Path("results/logs")
    ckpt_dir = Path("results/checkpoints")
    plots_dir = Path("results/plots")
    logs_dir.mkdir(parents=True, exist_ok=True)

    # Load available RL checkpoints
    rl_models: dict[str, Any] = {}
    tq_path = ckpt_dir / "tabular_q_single.npz"
    dqn_path = ckpt_dir / "dqn_single.zip"
    ppo_path = ckpt_dir / "ppo_single.zip"

    if tq_path.exists():
        rl_models["Tabular Q"] = TabularQAgent.load(tq_path)
    else:
        print(f"Warning: {tq_path} not found; skipping Tabular Q evaluation.")

    if dqn_path.exists():
        rl_models["DQN"] = load_dqn(dqn_path)
    else:
        print(f"Warning: {dqn_path} not found; skipping DQN evaluation.")

    if ppo_path.exists():
        rl_models["PPO"] = load_ppo(ppo_path)
    else:
        print(f"Warning: {ppo_path} not found; skipping PPO evaluation.")

    rows: list[dict[str, Any]] = []
    for scenario_name, route_file in SCENARIOS.items():
        slug = SCENARIO_SLUGS[scenario_name]

        # Load Fixed-Time and Max-Pressure baselines if present
        for label, prefix in [("Fixed-Time", "fixed_time"), ("Max-Pressure", "max_pressure")]:
            kpis = _load_baseline_summary(logs_dir, prefix=prefix, scenario_slug=slug)
            if kpis is not None:
                rows.append(
                    {
                        "Scenario": scenario_name,
                        "Agent": label,
                        "Avg Waiting Time (s)": round(float(kpis["avg_waiting_time"]), 2),
                        "Avg Queue Length (veh)": round(float(kpis["avg_queue_length"]), 2),
                        "Total Throughput (veh)": int(kpis["total_throughput"]),
                        "Avg Travel Time (s)": round(float(kpis["avg_travel_time"]), 2),
                        "Phase Switches": int(kpis["phase_switches"]),
                    }
                )

        # Evaluate RL agents deterministically
        for agent_name, model in rl_models.items():
            if not Path(route_file).exists():
                print(f"Warning: {route_file} not found; skipping {agent_name} on {scenario_name}.")
                continue
            print(f"Evaluating {agent_name} on {scenario_name} ({route_file})...")
            kpis = _evaluate_rl_agent(agent_name, model, route_file=route_file, seed=42)
            rows.append(
                {
                    "Scenario": scenario_name,
                    "Agent": agent_name,
                    "Avg Waiting Time (s)": round(float(kpis["avg_waiting_time"]), 2),
                    "Avg Queue Length (veh)": round(float(kpis["avg_queue_length"]), 2),
                    "Total Throughput (veh)": int(kpis["total_throughput"]),
                    "Avg Travel Time (s)": round(float(kpis["avg_travel_time"]), 2),
                    "Phase Switches": int(kpis["phase_switches"]),
                }
            )

    benchmark_df = pd.DataFrame(rows)
    benchmark_csv = logs_dir / "single_intersection_benchmark.csv"
    benchmark_df.to_csv(benchmark_csv, index=False)

    print("\n=== Single Intersection Benchmark Summary ===")
    if benchmark_df.empty:
        print("No evaluation results found.")
    else:
        print(benchmark_df.to_string(index=False))
    print(f"\nSaved master benchmark table to: {benchmark_csv}")

    _plot_learning_curves(logs_dir=logs_dir, plots_dir=plots_dir)
    _plot_benchmark_comparison(df=benchmark_df, plots_dir=plots_dir)


if __name__ == "__main__":
    main()
