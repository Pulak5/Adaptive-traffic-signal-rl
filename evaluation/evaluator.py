"""Simulation evaluation harness supporting headless libsumo and traci GUI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from evaluation.metrics import TrafficMetricsTracker

try:
    import libsumo  # type: ignore[import-not-found]
except ImportError:
    libsumo = None

try:
    import traci  # type: ignore[import-not-found]
except ImportError:
    traci = None


class SignalController(Protocol):
    """Protocol for traffic signal controllers compatible with SimulationEvaluator."""

    def step(self, sim_step: int, conn: Any) -> bool:
        """Advance the controller by one step and return whether a switch occurred."""
        ...


class SimulationEvaluator:
    """Runs full-episode SUMO evaluations and reports traffic KPIs."""

    def __init__(
        self,
        sumocfg: str | Path,
        route_file: str | Path | None = None,
        max_steps: int = 3600,
        gui: bool = False,
        label: str = "eval",
    ) -> None:
        """Initialize the simulation evaluator.

        Args:
            sumocfg: Path to the ``.sumocfg`` configuration file.
            route_file: Optional route file path overriding the one in ``sumocfg``.
            max_steps: Maximum simulation steps to execute.
            gui: If ``True``, launch ``sumo-gui`` via ``traci``. Otherwise prefer
                headless ``libsumo`` with fallback to ``traci``.
            label: Connection label used when running with ``traci``.
        """
        self.sumocfg = Path(sumocfg)
        self.route_file = Path(route_file) if route_file is not None else None
        self.max_steps = max_steps
        self.gui = gui
        self.label = label

    def _build_sumo_args(self) -> list[str]:
        """Build CLI arguments for SUMO."""
        args = [
            "-c",
            str(self.sumocfg),
            "--no-step-log",
            "true",
        ]
        if self.route_file is not None:
            args.extend(["-r", str(self.route_file)])
        return args

    def _open_connection(self) -> tuple[Any, str]:
        """Start SUMO using libsumo (headless) or traci (GUI or fallback)."""
        sumo_args = self._build_sumo_args()
        use_traci = self.gui or (libsumo is None)

        if use_traci:
            if traci is None:
                raise ImportError(
                    "Neither 'libsumo' nor 'traci' could be imported. "
                    "Ensure SUMO and its Python bindings are installed."
                )
            binary = "sumo-gui" if self.gui else "sumo"
            traci.start([binary, *sumo_args], label=self.label)
            return traci.getConnection(self.label), f"traci ({binary})"

        libsumo.start(["sumo", *sumo_args])
        return libsumo, "libsumo (headless)"

    @staticmethod
    def print_summary(summary: dict[str, float | int], backend: str) -> None:
        """Print a formatted KPI summary table to stdout."""
        rows = [
            ("Backend", backend),
            ("Total Steps", str(summary["total_steps"])),
            ("Total Throughput (veh)", str(summary["total_throughput"])),
            ("Avg Waiting Time (s)", f"{summary['avg_waiting_time']:.2f}"),
            ("Avg Queue Length (veh)", f"{summary['avg_queue_length']:.2f}"),
            ("Avg Travel Time (s)", f"{summary['avg_travel_time']:.2f}"),
            ("Phase Switches", str(summary["phase_switches"])),
        ]
        width = max(len(k) for k, _ in rows) + 2
        val_width = max(len(v) for _, v in rows) + 2
        border = f"+-{'-' * width}-+-{'-' * val_width}-+"

        print("\n" + border)
        print(f"| {'Metric':<{width}} | {'Value':>{val_width}} |")
        print(border)
        for key, val in rows:
            print(f"| {key:<{width}} | {val:>{val_width}} |")
        print(border + "\n")

    def run(
        self,
        controller: SignalController,
        tracker: TrafficMetricsTracker | None = None,
        output_csv: str | Path | None = None,
    ) -> dict[str, float | int]:
        """Execute a full simulation episode and return summary KPIs.

        Args:
            controller: Signal controller implementing ``.step(sim_step, conn)``.
            tracker: Optional ``TrafficMetricsTracker`` instance. A new tracker
                is created if omitted.
            output_csv: Optional CSV path to save step-level and summary metrics.

        Returns:
            Dictionary of episode-level summary KPIs.
        """
        if not self.sumocfg.exists():
            raise FileNotFoundError(f"SUMO config file not found: {self.sumocfg}")
        if self.route_file is not None and not self.route_file.exists():
            raise FileNotFoundError(f"SUMO route file not found: {self.route_file}")

        metrics_tracker = tracker or TrafficMetricsTracker()
        conn: Any = None
        backend = "unknown"

        try:
            conn, backend = self._open_connection()
            for sim_step in range(self.max_steps):
                if sim_step > 0 and conn.simulation.getMinExpectedNumber() <= 0:
                    break
                switched = controller.step(sim_step, conn)
                conn.simulationStep()
                metrics_tracker.record_step(sim_step, conn, phase_switched=switched)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

        summary = metrics_tracker.to_dict()
        self.print_summary(summary, backend=backend)

        if output_csv is not None:
            saved_path = metrics_tracker.save_csv(output_csv)
            print(f"Saved metrics CSV to: {saved_path}")

        return summary
