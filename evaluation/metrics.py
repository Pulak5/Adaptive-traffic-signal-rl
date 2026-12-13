"""Step-level and episode-level traffic KPI tracking for SUMO simulations."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


class TrafficMetricsTracker:
    """Tracks traffic signal performance KPIs across a SUMO episode.

    Recorded episode KPIs:
        - ``avg_waiting_time``: Mean accumulated waiting time per vehicle (s).
        - ``avg_queue_length``: Mean halted vehicles (speed < 0.1 m/s) across
          controlled incoming lanes per simulation step.
        - ``total_throughput``: Cumulative vehicles that arrived at destination.
        - ``avg_travel_time``: Mean trip duration of completed vehicles (s).
        - ``phase_switches``: Total signal phase transitions.
    """

    def __init__(self, tls_id: str | None = None) -> None:
        """Initialize the metrics tracker.

        Args:
            tls_id: Optional traffic light ID whose controlled incoming lanes
                are monitored for queue length. If omitted, all traffic lights
                in the simulation (or ``"B1"`` if present) are used.
        """
        self.tls_id = tls_id
        self._controlled_lanes: list[str] | None = None

        self._vehicle_depart_steps: dict[str, int] = {}
        self._vehicle_waiting_times: dict[str, float] = {}
        self._completed_travel_times: list[float] = []

        self._step_queue_lengths: list[int] = []
        self._total_throughput = 0
        self._phase_switches = 0
        self._step_records: list[dict[str, float | int]] = []

    def _discover_controlled_lanes(self, conn: Any) -> list[str]:
        """Discover unique controlled incoming lanes from the SUMO connection."""
        tls_ids = list(conn.trafficlight.getIDList())
        if not tls_ids:
            return []

        if self.tls_id is not None and self.tls_id in tls_ids:
            target_ids = [self.tls_id]
        elif "B1" in tls_ids:
            target_ids = ["B1"]
        else:
            target_ids = tls_ids

        lanes: list[str] = []
        for tid in target_ids:
            lanes.extend(conn.trafficlight.getControlledLanes(tid))
        return list(dict.fromkeys(lanes))

    def record_step(
        self,
        sim_step: int,
        conn: Any,
        phase_switched: bool = False,
    ) -> dict[str, float | int]:
        """Record metrics for a single simulation step.

        Args:
            sim_step: Current simulation step index.
            conn: Active ``libsumo`` or ``traci`` connection module.
            phase_switched: Whether a signal phase switch occurred on this step.

        Returns:
            Dictionary of step-level metrics for the current step.
        """
        if self._controlled_lanes is None:
            self._controlled_lanes = self._discover_controlled_lanes(conn)

        if phase_switched:
            self._phase_switches += 1

        # Track newly departed and active vehicles
        active_ids = list(conn.vehicle.getIDList())
        step_waiting_sum = 0.0
        for veh_id in active_ids:
            if veh_id not in self._vehicle_depart_steps:
                self._vehicle_depart_steps[veh_id] = sim_step
            acc_wait = float(conn.vehicle.getAccumulatedWaitingTime(veh_id))
            prev_wait = self._vehicle_waiting_times.get(veh_id, 0.0)
            if acc_wait > prev_wait:
                self._vehicle_waiting_times[veh_id] = acc_wait
            else:
                self._vehicle_waiting_times.setdefault(veh_id, prev_wait)
            step_waiting_sum += acc_wait

        step_avg_wait = step_waiting_sum / len(active_ids) if active_ids else 0.0

        # Queue length: halted vehicles (speed < 0.1 m/s) across controlled incoming lanes
        step_queue = 0
        for lane_id in self._controlled_lanes:
            step_queue += int(conn.lane.getLastStepHaltingNumber(lane_id))
        self._step_queue_lengths.append(step_queue)

        # Throughput & travel times for vehicles arriving at their destination
        arrived_ids = list(conn.simulation.getArrivedIDList())
        self._total_throughput += len(arrived_ids)
        for veh_id in arrived_ids:
            depart_step = self._vehicle_depart_steps.get(veh_id)
            if depart_step is not None:
                self._completed_travel_times.append(float(sim_step - depart_step))

        record: dict[str, float | int] = {
            "step": sim_step,
            "active_vehicles": len(active_ids),
            "step_avg_waiting_time": round(step_avg_wait, 4),
            "queue_length": step_queue,
            "arrived_step": len(arrived_ids),
            "cumulative_throughput": self._total_throughput,
            "cumulative_phase_switches": self._phase_switches,
        }
        self._step_records.append(record)
        return record

    def to_dict(self) -> dict[str, float | int]:
        """Compute episode-level summary KPIs.

        Returns:
            Dictionary containing ``avg_waiting_time``, ``avg_queue_length``,
            ``total_throughput``, ``avg_travel_time``, ``phase_switches``, and
            ``total_steps``.
        """
        avg_waiting_time = (
            sum(self._vehicle_waiting_times.values()) / len(self._vehicle_waiting_times)
            if self._vehicle_waiting_times
            else 0.0
        )
        avg_queue_length = (
            sum(self._step_queue_lengths) / len(self._step_queue_lengths)
            if self._step_queue_lengths
            else 0.0
        )
        avg_travel_time = (
            sum(self._completed_travel_times) / len(self._completed_travel_times)
            if self._completed_travel_times
            else 0.0
        )

        return {
            "avg_waiting_time": round(avg_waiting_time, 4),
            "avg_queue_length": round(avg_queue_length, 4),
            "total_throughput": self._total_throughput,
            "avg_travel_time": round(avg_travel_time, 4),
            "phase_switches": self._phase_switches,
            "total_steps": len(self._step_records),
        }

    def save_csv(self, filepath: str | Path) -> Path:
        """Save step-level time series and episode summary metrics to CSV.

        Writes the step-level time series to ``filepath`` and the episode-level
        summary KPIs to ``<parent>/<stem>_summary.csv``.

        Args:
            filepath: Destination CSV path for the step-level time series.

        Returns:
            Resolved ``Path`` to the saved step-level CSV file.
        """
        out_path = Path(filepath)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = [
            "step",
            "active_vehicles",
            "step_avg_waiting_time",
            "queue_length",
            "arrived_step",
            "cumulative_throughput",
            "cumulative_phase_switches",
        ]
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self._step_records)

        summary_path = out_path.with_name(f"{out_path.stem}_summary.csv")
        summary = self.to_dict()
        with summary_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
            writer.writeheader()
            writer.writerow(summary)

        return out_path
