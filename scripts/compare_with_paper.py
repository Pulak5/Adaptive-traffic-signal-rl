"""Train and benchmark Genders & Razavi (2016) vs. DTSE-Hybrid-PPO & baselines."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.dqn_agent import load_dqn
from agents.dtse_ppo import load_dtse_ppo, train_dtse_ppo
from agents.fixed_time import FixedTimeController
from agents.genders_dqn import GendersDQTSCAAgent
from agents.max_pressure import MaxPressureController
from agents.ppo_agent import load_ppo
from envs.sumo_dtse_env import DTSESingleIntersectionEnv
from envs.sumo_single_env import SingleIntersectionEnv
from evaluation.evaluator import SimulationEvaluator
from evaluation.metrics import TrafficMetricsTracker
from scripts.generate_weibull_burr import generate_weibull_burr_routes

REGIMES: dict[str, str] = {
    "Uniform": "nets/1x1/uniform.rou.xml",
    "Rush Hour": "nets/1x1/rush_hour.rou.xml",
    "Bursty": "nets/1x1/bursty.rou.xml",
    "Weibull-Burr (Paper 2016)": "nets/1x1/weibull_burr.rou.xml",
}


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for training and evaluating paper vs. ours."""
    parser = argparse.ArgumentParser(
        description="Train and compare Genders-2016 DQTSCA vs. DTSE-1D-CNN-PPO."
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train Genders-2016 DQTSCA and DTSE-Hybrid-PPO checkpoints.",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Run full 4-regime comparison benchmark across all 6 controllers.",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=150000,
        help="Training timesteps for --train (default: 150000).",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=4,
        help="Parallel SubprocVecEnv workers for DTSE-PPO (default: 4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    return parser.parse_args()


def _train_models(timesteps: int, n_envs: int, seed: int) -> None:
    """Train Genders-2016 DQTSCA and our DTSE-Hybrid-PPO."""
    print("\n=== Training Genders & Razavi (2016) DQTSCA ===")
    t0 = time.perf_counter()
    env = DTSESingleIntersectionEnv(
        sumocfg_path="nets/1x1/single.sumocfg",
        route_file="nets/1x1/uniform.rou.xml",
        reward_mode="paper_delay",
        use_libsumo=True,
    )
    try:
        agent = GendersDQTSCAAgent(
            num_lanes=env.num_lanes,
            num_cells=env.dtse.num_cells,
            num_phases=env.num_phases,
            num_actions=int(env.action_space.n),
            obs_dim=int(env.observation_space.shape[0]),
            seed=seed,
            device="cpu",
        )
        agent.train(
            env=env,
            timesteps=timesteps,
            log_csv="results/logs/genders_dqn_train.csv",
        )
        ckpt = agent.save("results/checkpoints/genders_dqn_single.pt")
        print(f"Saved Genders-2016 DQTSCA to {ckpt} in {time.perf_counter() - t0:.1f}s")
    finally:
        env.close()

    print("\n=== Training Ours Improved (DTSE-1D-CNN-PPO) ===")
    t1 = time.perf_counter()
    train_dtse_ppo(
        route_file="nets/1x1/uniform.rou.xml",
        sumocfg_path="nets/1x1/single.sumocfg",
        total_timesteps=timesteps,
        n_envs=n_envs,
        seed=seed,
        save_path="results/checkpoints/dtse_ppo_single.zip",
    )
    print(f"Saved DTSE-Hybrid-PPO in {time.perf_counter() - t1:.1f}s")


def _eval_baseline(name: str, route_file: str) -> dict[str, float | int]:
    """Evaluate Fixed-Time or Max-Pressure on a 3,600s route file."""
    ctrl = (
        FixedTimeController(green_duration=30, yellow_duration=3)
        if name == "Fixed-Time"
        else MaxPressureController(decision_interval=5, yellow_duration=3)
    )
    tracker = TrafficMetricsTracker()
    evaluator = SimulationEvaluator(
        sumocfg="nets/1x1/single.sumocfg",
        route_file=route_file,
        max_steps=3600,
        gui=False,
    )
    return evaluator.run(controller=ctrl, tracker=tracker)


def _eval_single_env_rl(model: Any, route_file: str, seed: int) -> dict[str, float | int]:
    """Evaluate MLP-DQN or MLP-PPO on SingleIntersectionEnv."""
    env = SingleIntersectionEnv(
        sumocfg_path="nets/1x1/single.sumocfg",
        route_file=route_file,
        max_steps=3600,
        use_gui=False,
        use_libsumo=False,
    )
    try:
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(int(action))
            done = bool(terminated or truncated)
        return env.get_episode_kpis()
    finally:
        env.close()


def _eval_dtse_env_rl(
    model: Any,
    is_sb3: bool,
    reward_mode: str,
    route_file: str,
    seed: int,
) -> dict[str, float | int]:
    """Evaluate Genders-2016 DQTSCA or DTSE-1D-CNN-PPO on DTSESingleIntersectionEnv."""
    env = DTSESingleIntersectionEnv(
        sumocfg_path="nets/1x1/single.sumocfg",
        route_file=route_file,
        max_steps=3600,
        reward_mode=reward_mode,
        use_gui=False,
        use_libsumo=not is_sb3,
    )
    try:
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            if is_sb3:
                action, _ = model.predict(obs, deterministic=True)
            else:
                action = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(int(action))
            done = bool(terminated or truncated)
        return env.get_episode_kpis()
    finally:
        env.close()


def _plot_comparison(df: pd.DataFrame, out_path: Path) -> None:
    """Plot grouped bar comparison across all 4 regimes."""
    if df.empty:
        return

    regimes = [r for r in REGIMES if r in df["Scenario"].unique()]
    agents = [
        a
        for a in (
            "Fixed-Time",
            "Max-Pressure",
            "Our MLP-DQN",
            "Our MLP-PPO",
            "Genders-2016 (DTSE-2D-CNN-DQN)",
            "Ours Improved (DTSE-1D-CNN-PPO)",
        )
        if a in df["Agent"].unique()
    ]
    if not regimes or not agents:
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8))
    metrics = [
        ("Avg Waiting Time (s)", "Average Waiting Time (s)"),
        ("Avg Queue Length (veh)", "Average Queue Length (veh)"),
    ]
    colors = ["#64748b", "#3b82f6", "#f59e0b", "#8b5cf6", "#ef4444", "#10b981"]

    x = np.arange(len(regimes))
    width = 0.80 / len(agents)

    for ax, (col, ylabel) in zip(axes, metrics):
        for idx, agent in enumerate(agents):
            vals = []
            for reg in regimes:
                sub = df[(df["Scenario"] == reg) & (df["Agent"] == agent)]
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
        ax.set_xticklabels(regimes, rotation=12, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel, fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.legend(frameon=False, fontsize=8)

    fig.suptitle(
        "Head-to-Head Benchmark: Genders & Razavi (2016) vs. DTSE-1D-CNN-PPO",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved comparison plot to: {out_path}")


def _print_improvement_summary(df: pd.DataFrame) -> None:
    """Print percentage improvement of Ours Improved over Genders-2016."""
    g_name = "Genders-2016 (DTSE-2D-CNN-DQN)"
    o_name = "Ours Improved (DTSE-1D-CNN-PPO)"
    print("\n=== Improvement: Ours Improved (DTSE-1D-CNN-PPO) vs. Genders-2016 ===")
    for reg in REGIMES:
        g_row = df[(df["Scenario"] == reg) & (df["Agent"] == g_name)]
        o_row = df[(df["Scenario"] == reg) & (df["Agent"] == o_name)]
        if g_row.empty or o_row.empty:
            continue
        gw, ow = float(g_row["Avg Waiting Time (s)"].iloc[0]), float(o_row["Avg Waiting Time (s)"].iloc[0])
        gq, oq = float(g_row["Avg Queue Length (veh)"].iloc[0]), float(o_row["Avg Queue Length (veh)"].iloc[0])
        gt, ot = float(g_row["Total Throughput (veh)"].iloc[0]), float(o_row["Total Throughput (veh)"].iloc[0])
        w_imp = ((gw - ow) / gw * 100.0) if gw > 0 else 0.0
        q_imp = ((gq - oq) / gq * 100.0) if gq > 0 else 0.0
        t_imp = ((ot - gt) / gt * 100.0) if gt > 0 else 0.0
        print(
            f"  {reg:<26} | Wait: {w_imp:+6.1f}% | Queue: {q_imp:+6.1f}% | Throughput: {t_imp:+6.1f}%"
        )


def _evaluate_all(seed: int) -> None:
    """Run full 6-controller evaluation across all 4 regimes."""
    wb_path = Path(REGIMES["Weibull-Burr (Paper 2016)"])
    if not wb_path.exists():
        generate_weibull_burr_routes(output_path=wb_path, seed=seed)

    ckpt_dir = Path("results/checkpoints")
    dqn_model = load_dqn(ckpt_dir / "dqn_single.zip") if (ckpt_dir / "dqn_single.zip").exists() else None
    ppo_model = load_ppo(ckpt_dir / "ppo_single.zip") if (ckpt_dir / "ppo_single.zip").exists() else None
    genders_model = (
        GendersDQTSCAAgent.load(ckpt_dir / "genders_dqn_single.pt", device="cpu")
        if (ckpt_dir / "genders_dqn_single.pt").exists()
        else None
    )
    dtse_ppo_model = (
        load_dtse_ppo(ckpt_dir / "dtse_ppo_single.zip")
        if (ckpt_dir / "dtse_ppo_single.zip").exists()
        else None
    )

    rows: list[dict[str, Any]] = []
    for scenario_name, route_file in REGIMES.items():
        if not Path(route_file).exists():
            print(f"Warning: {route_file} missing; skipping {scenario_name}.")
            continue

        candidates: list[tuple[str, dict[str, float | int] | None]] = [
            ("Fixed-Time", _eval_baseline("Fixed-Time", route_file)),
            ("Max-Pressure", _eval_baseline("Max-Pressure", route_file)),
            (
                "Our MLP-DQN",
                _eval_single_env_rl(dqn_model, route_file, seed) if dqn_model is not None else None,
            ),
            (
                "Our MLP-PPO",
                _eval_single_env_rl(ppo_model, route_file, seed) if ppo_model is not None else None,
            ),
            (
                "Genders-2016 (DTSE-2D-CNN-DQN)",
                _eval_dtse_env_rl(genders_model, False, "paper_delay", route_file, seed)
                if genders_model is not None
                else None,
            ),
            (
                "Ours Improved (DTSE-1D-CNN-PPO)",
                _eval_dtse_env_rl(dtse_ppo_model, True, "fair_hybrid", route_file, seed)
                if dtse_ppo_model is not None
                else None,
            ),
        ]

        for agent_name, kpis in candidates:
            if kpis is None:
                continue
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

    df = pd.DataFrame(rows)
    out_csv = Path("results/logs/paper_comparison_benchmark.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    print("\n=== Paper Comparison Benchmark (4 Regimes x 6 Controllers) ===")
    if df.empty:
        print("No evaluation results produced.")
    else:
        print(df.to_string(index=False))
        _print_improvement_summary(df)
        _plot_comparison(df, Path("results/plots/paper_vs_ours_comparison.png"))
    print(f"\nSaved benchmark CSV to: {out_csv}")


def main() -> None:
    """Run training and/or evaluation based on CLI flags."""
    args = parse_args()
    if not args.train and not args.eval:
        print("Specify --train and/or --eval. Run with --help for options.")
        return

    if args.train:
        _train_models(timesteps=args.timesteps, n_envs=args.n_envs, seed=args.seed)
    if args.eval:
        _evaluate_all(seed=args.seed)


if __name__ == "__main__":
    main()
