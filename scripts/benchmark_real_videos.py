"""Multi-video Open-Loop Vision & Closed-Loop SUMO Real-to-Sim benchmark."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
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
from agents.dtse_ppo import load_dtse_ppo
from agents.fixed_time import FixedTimeController
from agents.genders_dqn import GendersDQTSCAAgent
from agents.max_pressure import MaxPressureController
from agents.ppo_agent import load_ppo
from envs.sumo_dtse_env import DTSESingleIntersectionEnv
from envs.sumo_single_env import SingleIntersectionEnv
from evaluation.evaluator import SimulationEvaluator
from evaluation.metrics import TrafficMetricsTracker
from vision.lane_calibrator import IntersectionCalibrator
from vision.video_rl_runner import VideoTrafficRLTester

OPENLOOP_AGENTS: list[tuple[str, str]] = [
    ("Genders-2016 (DTSE-2D-CNN-DQN)", "genders_dqn"),
    ("Ours Improved (DTSE-1D-CNN-PPO)", "dtse_ppo"),
    ("Our MLP-DQN", "dqn"),
    ("Our MLP-PPO", "ppo"),
]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for multi-video real-world benchmarking."""
    parser = argparse.ArgumentParser(
        description="Benchmark RL models on real intersection videos (Open-Loop + Closed-Loop SUMO)."
    )
    parser.add_argument(
        "--pairs",
        nargs="*",
        default=None,
        help=(
            "Optional video/config pairs formatted as "
            "'name=path/to/video.mp4:path/to/lanes.json'. "
            "If omitted, auto-discovers data/videos/*.mp4."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Inference device for YOLO & RL policies (default: cpu).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for closed-loop SUMO evaluation (default: 42).",
    )
    return parser.parse_args()


def _discover_pairs(raw_pairs: list[str] | None) -> list[tuple[str, Path, Path]]:
    """Resolve (video_name, video_path, config_path) tuples."""
    resolved: list[tuple[str, Path, Path]] = []
    default_cfg = Path("configs/video_lanes_default.json")

    if raw_pairs:
        for item in raw_pairs:
            if "=" not in item:
                raise ValueError(f"Invalid --pairs entry '{item}'. Expected name=video[:config].")
            name, rest = item.split("=", maxsplit=1)
            if ":" in rest:
                vid_str, cfg_str = rest.split(":", maxsplit=1)
                cfg_path = Path(cfg_str)
            else:
                vid_str = rest
                candidate = Path(f"configs/lanes_{name}.json")
                cfg_path = candidate if candidate.exists() else default_cfg
            resolved.append((name, Path(vid_str), cfg_path))
        return resolved

    videos_dir = Path("data/videos")
    if not videos_dir.exists():
        return []
    for vid_path in sorted(videos_dir.glob("*.mp4")):
        name = vid_path.stem
        candidate = Path(f"configs/lanes_{name}.json")
        cfg_path = candidate if candidate.exists() else default_cfg
        resolved.append((name, vid_path, cfg_path))
    return resolved


def _eval_closedloop_baseline(name: str, route_file: str) -> dict[str, float | int]:
    """Run Fixed-Time or Max-Pressure on an extracted real-video SUMO route."""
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


def _eval_closedloop_single(model: Any, route_file: str, seed: int) -> dict[str, float | int]:
    """Run MLP-DQN or MLP-PPO on SingleIntersectionEnv."""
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
            act, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = env.step(int(act))
            done = bool(term or trunc)
        return env.get_episode_kpis()
    finally:
        env.close()


def _eval_closedloop_dtse(
    model: Any,
    is_sb3: bool,
    reward_mode: str,
    route_file: str,
    seed: int,
) -> dict[str, float | int]:
    """Run Genders-2016 or DTSE-1D-CNN-PPO on DTSESingleIntersectionEnv."""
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
                act, _ = model.predict(obs, deterministic=True)
            else:
                act = model.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = env.step(int(act))
            done = bool(term or trunc)
        return env.get_episode_kpis()
    finally:
        env.close()


def _plot_benchmark(
    open_df: pd.DataFrame,
    closed_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Create 300-DPI 2-panel Open-Loop Vision + Closed-Loop SUMO figure."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8))

    # Left: Open-Loop Vision Queue Service Gain (%) across videos
    ax_left = axes[0]
    if not open_df.empty:
        videos = list(dict.fromkeys(open_df["Video"]))
        agents = list(dict.fromkeys(open_df["Agent"]))
        x = np.arange(len(videos))
        w = 0.78 / max(1, len(agents))
        colors = ["#ef4444", "#10b981", "#f59e0b", "#8b5cf6"]
        for i, ag in enumerate(agents):
            vals = [
                float(
                    open_df[(open_df["Video"] == v) & (open_df["Agent"] == ag)][
                        "Queue Service Gain (%)"
                    ].iloc[0]
                )
                if not open_df[(open_df["Video"] == v) & (open_df["Agent"] == ag)].empty
                else 0.0
                for v in videos
            ]
            offset = (i - (len(agents) - 1) / 2.0) * w
            ax_left.bar(x + offset, vals, width=w * 0.92, label=ag, color=colors[i % len(colors)])
        ax_left.axhline(0.0, color="#475569", linewidth=1.0)
        ax_left.set_xticks(x)
        ax_left.set_xticklabels(videos, rotation=10, ha="right")
        ax_left.set_ylabel("Queue Served Gain vs. Fixed-Time (%)")
        ax_left.set_title("Open-Loop Vision Shadow Mode", fontsize=11.5, fontweight="bold")
        ax_left.grid(axis="y", alpha=0.25, linestyle="--")
        ax_left.legend(frameon=False, fontsize=8)

    # Right: Closed-Loop SUMO Avg Waiting Time (s) across extracted real traces
    ax_right = axes[1]
    if not closed_df.empty:
        videos = list(dict.fromkeys(closed_df["Video"]))
        agents = list(dict.fromkeys(closed_df["Agent"]))
        x = np.arange(len(videos))
        w = 0.80 / max(1, len(agents))
        colors = ["#64748b", "#3b82f6", "#f59e0b", "#8b5cf6", "#ef4444", "#10b981"]
        for i, ag in enumerate(agents):
            vals = [
                float(
                    closed_df[(closed_df["Video"] == v) & (closed_df["Agent"] == ag)][
                        "Avg Waiting Time (s)"
                    ].iloc[0]
                )
                if not closed_df[(closed_df["Video"] == v) & (closed_df["Agent"] == ag)].empty
                else 0.0
                for v in videos
            ]
            offset = (i - (len(agents) - 1) / 2.0) * w
            ax_right.bar(x + offset, vals, width=w * 0.92, label=ag, color=colors[i % len(colors)])
        ax_right.set_xticks(x)
        ax_right.set_xticklabels(videos, rotation=10, ha="right")
        ax_right.set_ylabel("Average Waiting Time (s)")
        ax_right.set_title("Closed-Loop SUMO Real-to-Sim Digital Twin", fontsize=11.5, fontweight="bold")
        ax_right.grid(axis="y", alpha=0.25, linestyle="--")
        ax_right.legend(frameon=False, fontsize=8)

    fig.suptitle(
        "Real-World Intersection Video Benchmark (Vision Shadow Mode + SUMO Digital Twin)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved real-video benchmark figure to: {out_path}")


def _export_best_demo(open_df: pd.DataFrame, out_demo: Path) -> None:
    """Pick best (dtse_ppo vs ppo) annotated video and transcode 20s 540p H.264 clip."""
    if open_df.empty:
        return
    candidates = open_df[
        open_df["AgentKey"].isin(["dtse_ppo", "ppo"])
    ].copy()
    if candidates.empty:
        return

    zero_starv = candidates[candidates["Starvation Events"] == 0]
    pool = zero_starv if not zero_starv.empty else candidates
    best_row = pool.sort_values(by="RL Queue Served", ascending=False).iloc[0]
    src_video = Path(str(best_row["AnnotatedVideo"]))
    if not src_video.exists():
        print(f"Warning: best demo video source missing: {src_video}")
        return

    if shutil.which("ffmpeg") is None:
        print("Warning: ffmpeg not found on PATH; skipping GitHub demo compression.")
        return

    out_demo.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src_video),
        "-t",
        "20",
        "-vf",
        "scale=960:540:force_original_aspect_ratio=decrease,pad=960:540:(ow-iw)/2:(oh-ih)/2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "28",
        "-an",
        str(out_demo),
    ]
    subprocess.run(cmd, check=True)
    size_mb = out_demo.stat().st_size / (1024 * 1024)
    print(
        f"Exported GitHub demo clip ({best_row['Video']} / {best_row['Agent']}) "
        f"to {out_demo} ({size_mb:.2f} MB)"
    )


def main() -> None:
    """Run Stage 1 (Open-Loop Vision) and Stage 2 (Closed-Loop SUMO) across videos."""
    args = parse_args()
    pairs = _discover_pairs(args.pairs)
    if not pairs:
        print("No input videos found. Pass --pairs or place .mp4 files in data/videos/.")
        return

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

    open_rows: list[dict[str, Any]] = []
    closed_rows: list[dict[str, Any]] = []

    for video_name, video_path, cfg_path in pairs:
        if not video_path.exists():
            print(f"Warning: {video_path} not found; skipping '{video_name}'.")
            continue

        calibrator = IntersectionCalibrator(config_path=cfg_path)
        rou_out = Path(f"nets/1x1/real_{video_name}.rou.xml")

        # Stage 1: Open-Loop Vision Shadow Mode
        for idx, (agent_label, agent_key) in enumerate(OPENLOOP_AGENTS):
            out_vid = Path(f"results/videos/{video_name}_{agent_key}.mp4")
            try:
                tester = VideoTrafficRLTester(
                    agent_type=agent_key,
                    calibrator=calibrator,
                    device=args.device,
                )
            except FileNotFoundError as exc:
                print(f"Warning: skipping {agent_label} on {video_name}: {exc}")
                continue

            res = tester.run(
                video_path=video_path,
                output_video=out_vid,
                export_rou=rou_out if idx == 0 else None,
            )
            rl_q = int(res["rl_green_queue_served"])
            fx_q = int(res["fixed_green_queue_served"])
            gain_pct = ((rl_q - fx_q) / max(1, fx_q)) * 100.0
            open_rows.append(
                {
                    "Video": video_name,
                    "Agent": agent_label,
                    "AgentKey": agent_key,
                    "Frames": int(res["frames_processed"]),
                    "Vehicles Tracked": int(res["vehicles_tracked"]),
                    "RL Queue Served": rl_q,
                    "Fixed-Time Queue Served": fx_q,
                    "Queue Service Gain (%)": round(gain_pct, 2),
                    "Starvation Events": int(res["rl_starvation_events"]),
                    "Phase Switches": int(res["phase_switches"]),
                    "AnnotatedVideo": str(out_vid),
                }
            )

        # Stage 2: Closed-Loop SUMO Real-to-Sim Digital Twin
        if not rou_out.exists():
            print(f"Warning: {rou_out} not generated; skipping closed-loop for '{video_name}'.")
            continue

        closed_candidates: list[tuple[str, dict[str, float | int] | None]] = [
            ("Fixed-Time", _eval_closedloop_baseline("Fixed-Time", str(rou_out))),
            ("Max-Pressure", _eval_closedloop_baseline("Max-Pressure", str(rou_out))),
            (
                "Our MLP-DQN",
                _eval_closedloop_single(dqn_model, str(rou_out), args.seed)
                if dqn_model is not None
                else None,
            ),
            (
                "Our MLP-PPO",
                _eval_closedloop_single(ppo_model, str(rou_out), args.seed)
                if ppo_model is not None
                else None,
            ),
            (
                "Genders-2016 (DTSE-2D-CNN-DQN)",
                _eval_closedloop_dtse(genders_model, False, "paper_delay", str(rou_out), args.seed)
                if genders_model is not None
                else None,
            ),
            (
                "Ours Improved (DTSE-1D-CNN-PPO)",
                _eval_closedloop_dtse(dtse_ppo_model, True, "fair_hybrid", str(rou_out), args.seed)
                if dtse_ppo_model is not None
                else None,
            ),
        ]

        for ag_label, kpis in closed_candidates:
            if kpis is None:
                continue
            closed_rows.append(
                {
                    "Video": video_name,
                    "Agent": ag_label,
                    "Avg Waiting Time (s)": round(float(kpis["avg_waiting_time"]), 2),
                    "Avg Queue Length (veh)": round(float(kpis["avg_queue_length"]), 2),
                    "Total Throughput (veh)": int(kpis["total_throughput"]),
                    "Avg Travel Time (s)": round(float(kpis["avg_travel_time"]), 2),
                    "Phase Switches": int(kpis["phase_switches"]),
                }
            )

    logs_dir = Path("results/logs")
    logs_dir.mkdir(parents=True, exist_ok=True)

    open_df = pd.DataFrame(open_rows)
    closed_df = pd.DataFrame(closed_rows)

    open_csv = logs_dir / "real_video_openloop_benchmark.csv"
    closed_csv = logs_dir / "real_video_closedloop_benchmark.csv"

    open_save_df = open_df.drop(columns=["AgentKey", "AnnotatedVideo"], errors="ignore")
    open_save_df.to_csv(open_csv, index=False)
    closed_df.to_csv(closed_csv, index=False)

    print("\n=== Stage 1: Open-Loop Vision Shadow Mode ===")
    print(open_save_df.to_string(index=False) if not open_save_df.empty else "No results.")
    print("\n=== Stage 2: Closed-Loop SUMO Real-to-Sim ===")
    print(closed_df.to_string(index=False) if not closed_df.empty else "No results.")

    _plot_benchmark(open_df, closed_df, Path("results/plots/real_video_benchmark.png"))
    _export_best_demo(open_df, Path("results/plots/real_video_best_demo.mp4"))


if __name__ == "__main__":
    main()
