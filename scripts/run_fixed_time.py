"""CLI entrypoint to evaluate the fixed-time traffic signal baseline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path when invoked as `python scripts/run_fixed_time.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.fixed_time import FixedTimeController
from evaluation.evaluator import SimulationEvaluator
from evaluation.metrics import TrafficMetricsTracker


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the fixed-time baseline runner."""
    parser = argparse.ArgumentParser(
        description="Run the fixed-time traffic signal baseline on a SUMO network."
    )
    parser.add_argument(
        "--sumocfg",
        type=str,
        default="nets/1x1/single.sumocfg",
        help="Path to the SUMO configuration file (default: nets/1x1/single.sumocfg).",
    )
    parser.add_argument(
        "--route-file",
        type=str,
        default=None,
        help="Optional SUMO route file override (e.g., nets/1x1/bursty.rou.xml).",
    )
    parser.add_argument(
        "--green-duration",
        type=int,
        default=30,
        help="Green phase duration in seconds (default: 30).",
    )
    parser.add_argument(
        "--yellow-duration",
        type=int,
        default=3,
        help="Yellow phase duration in seconds (default: 3).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=3600,
        help="Maximum simulation steps in seconds (default: 3600).",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch sumo-gui via traci instead of headless libsumo.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/logs/fixed_time_baseline.csv",
        help="Output CSV path for step-level metrics (default: results/logs/fixed_time_baseline.csv).",
    )
    return parser.parse_args()


def main() -> None:
    """Run the fixed-time baseline evaluation."""
    args = parse_args()

    controller = FixedTimeController(
        green_duration=args.green_duration,
        yellow_duration=args.yellow_duration,
    )
    tracker = TrafficMetricsTracker()
    evaluator = SimulationEvaluator(
        sumocfg=args.sumocfg,
        route_file=args.route_file,
        max_steps=args.steps,
        gui=args.gui,
    )
    evaluator.run(
        controller=controller,
        tracker=tracker,
        output_csv=args.output,
    )


if __name__ == "__main__":
    main()
