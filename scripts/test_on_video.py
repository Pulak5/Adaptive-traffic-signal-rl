"""CLI entrypoint for real-world traffic video RL inference & SUMO route export."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vision.lane_calibrator import IntersectionCalibrator
from vision.video_rl_runner import VideoTrafficRLTester


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for real-world video RL testing."""
    parser = argparse.ArgumentParser(
        description="Test a trained RL traffic signal agent on real intersection video."
    )
    parser.add_argument(
        "--video",
        type=str,
        required=True,
        help="Path to input intersection video (.mp4 / .avi).",
    )
    parser.add_argument(
        "--agent",
        type=str,
        default="dtse_ppo",
        choices=["ppo", "dtse_ppo", "dqn", "genders_dqn"],
        help="Trained RL policy to evaluate (default: dtse_ppo).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/video_lanes_default.json",
        help="Path to lane ROI calibration JSON (default: configs/video_lanes_default.json).",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Launch interactive lane ROI calibration before running.",
    )
    parser.add_argument(
        "--calib-sec",
        type=float,
        default=2.0,
        help="Timestamp in seconds to seek before grabbing calibration frame (default: 2.0).",
    )
    parser.add_argument(
        "--export-rou",
        type=str,
        default="nets/1x1/real_video.rou.xml",
        help="Output path for closed-loop SUMO route XML (default: nets/1x1/real_video.rou.xml).",
    )
    parser.add_argument(
        "--output-video",
        type=str,
        default="results/videos/rl_annotated_output.mp4",
        help="Output path for annotated HUD video (default: results/videos/rl_annotated_output.mp4).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Inference device for PyTorch / SB3 policy (default: cpu).",
    )
    return parser.parse_args()


def main() -> None:
    """Run optional interactive calibration, video RL inference, and SUMO export."""
    args = parse_args()

    calibrator = IntersectionCalibrator(config_path=args.config)
    if args.calibrate:
        saved_cfg = calibrator.calibrate_interactive(
            args.video, save_path=args.config, calib_sec=args.calib_sec
        )
        print(f"Saved lane calibration config to: {saved_cfg}")

    tester = VideoTrafficRLTester(
        agent_type=args.agent,
        calibrator=calibrator,
        device=args.device,
    )
    summary = tester.run(
        video_path=args.video,
        output_video=args.output_video,
        export_rou=args.export_rou,
    )

    print("\n=== Real-World Video RL Inference Summary ===")
    for k, v in summary.items():
        print(f"  {k:<26}: {v}")


if __name__ == "__main__":
    main()
