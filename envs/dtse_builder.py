"""Discrete Traffic State Encoding (DTSE) feature extractor for SUMO."""

from __future__ import annotations

from typing import Any

import numpy as np


class DTSEExtractor:
    """Builds 2D lane-by-cell DTSE tensors and macroscopic lane telemetry."""

    def __init__(
        self,
        segment_length: float = 75.0,
        cell_length: float = 5.0,
        max_lane_capacity: int = 30,
    ) -> None:
        """Initialize the DTSE spatial discretization parameters.

        Args:
            segment_length: Upstream distance from stop line in meters (default: 75.0).
            cell_length: Spatial cell resolution in meters (default: 5.0).
            max_lane_capacity: Normalization denominator for macroscopic lane counts.
        """
        if segment_length <= 0 or cell_length <= 0:
            raise ValueError("segment_length and cell_length must be positive.")
        self.segment_length = segment_length
        self.cell_length = cell_length
        self.num_cells = int(round(segment_length / cell_length))
        self.max_lane_capacity = max_lane_capacity

    def extract(
        self,
        conn: Any,
        lane_ids: list[str],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract DTSE presence, normalized speed, and macroscopic lane telemetry.

        Cells are ordered from stop line (index ``0``) upstream to index ``num_cells - 1``.

        Args:
            conn: Active ``libsumo`` or ``traci`` connection.
            lane_ids: Ordered list of controlled incoming lane IDs.

        Returns:
            Tuple ``(presence, speed, macro_telemetry)`` where:
                - ``presence`` has shape ``(num_lanes, num_cells)``
                - ``speed`` has shape ``(num_lanes, num_cells)``
                - ``macro_telemetry`` has shape ``(num_lanes * 2,)``
        """
        num_lanes = len(lane_ids)
        presence = np.zeros((num_lanes, self.num_cells), dtype=np.float32)
        speed = np.zeros((num_lanes, self.num_cells), dtype=np.float32)
        halted_ratios = np.zeros(num_lanes, dtype=np.float32)
        density_ratios = np.zeros(num_lanes, dtype=np.float32)

        for lane_idx, lane_id in enumerate(lane_ids):
            lane_len = float(conn.lane.getLength(lane_id))
            max_speed = max(1e-3, float(conn.lane.getMaxSpeed(lane_id)))

            halted_ratios[lane_idx] = min(
                1.0, float(conn.lane.getLastStepHaltingNumber(lane_id)) / self.max_lane_capacity
            )
            density_ratios[lane_idx] = min(
                1.0, float(conn.lane.getLastStepVehicleNumber(lane_id)) / self.max_lane_capacity
            )

            for vid in conn.lane.getLastStepVehicleIDs(lane_id):
                pos_on_lane = float(conn.vehicle.getLanePosition(vid))
                dist_from_stop = lane_len - pos_on_lane
                if 0.0 <= dist_from_stop < self.segment_length:
                    cell_idx = min(
                        self.num_cells - 1,
                        max(0, int(dist_from_stop / self.cell_length)),
                    )
                    veh_speed = float(conn.vehicle.getSpeed(vid))
                    norm_speed = min(1.0, max(0.0, veh_speed / max_speed))
                    presence[lane_idx, cell_idx] = 1.0
                    speed[lane_idx, cell_idx] = norm_speed

        macro = np.concatenate([halted_ratios, density_ratios]).astype(np.float32)
        return presence, speed, np.clip(macro, 0.0, 1.0)

    @staticmethod
    def flatten_dtse(
        presence: np.ndarray,
        speed: np.ndarray,
        phase_one_hot: np.ndarray,
        macro: np.ndarray | None = None,
    ) -> np.ndarray:
        """Flatten DTSE matrices, optional macroscopic telemetry, and phase one-hot."""
        parts = [presence.ravel(), speed.ravel()]
        if macro is not None:
            parts.append(macro.ravel())
        parts.append(phase_one_hot.ravel())
        return np.clip(np.concatenate(parts), 0.0, 1.0).astype(np.float32)

    @staticmethod
    def unflatten_dtse(
        obs: np.ndarray,
        num_lanes: int,
        num_cells: int,
        num_phases: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Unflatten observation vector into (presence, speed, macro, phase_one_hot)."""
        dtse_size = num_lanes * num_cells
        presence = obs[:dtse_size].reshape(num_lanes, num_cells)
        speed = obs[dtse_size : 2 * dtse_size].reshape(num_lanes, num_cells)
        macro = obs[2 * dtse_size : -num_phases]
        phase = obs[-num_phases:]
        return presence, speed, macro, phase
