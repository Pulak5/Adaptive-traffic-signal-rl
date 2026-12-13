"""Max-Pressure adaptive traffic signal controller for SUMO intersections."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class _GreenPhaseInfo:
    """Metadata and lane mappings for a single green signal phase."""

    phase_index: int
    state: str
    in_lanes: tuple[str, ...]
    out_lanes: tuple[str, ...]


class MaxPressureController:
    """Adaptive Max-Pressure traffic signal controller.

    Every ``decision_interval`` seconds (when not in a yellow clearance
    transition), evaluates the pressure of each green phase:

        Pressure(p) = sum(halted(l) for l in In(p)) - sum(halted(l') for l' in Out(p))

    and selects ``argmax_p Pressure(p)``. Switching to a different green phase
    triggers a ``yellow_duration``-second yellow clearance transition first.
    """

    def __init__(
        self,
        decision_interval: int = 5,
        yellow_duration: int = 3,
        tls_id: str | None = None,
    ) -> None:
        """Initialize the Max-Pressure controller.

        Args:
            decision_interval: Seconds between pressure evaluations.
            yellow_duration: Duration in seconds of yellow clearance on switch.
            tls_id: Optional traffic light ID. Defaults to ``"B1"`` if present,
                otherwise the first available traffic light ID.
        """
        if decision_interval <= 0:
            raise ValueError("decision_interval must be a positive integer.")
        if yellow_duration <= 0:
            raise ValueError("yellow_duration must be a positive integer.")

        self.decision_interval = decision_interval
        self.yellow_duration = yellow_duration
        self.tls_id = tls_id

        self._initialized = False
        self._program_id = "0"
        self._green_phases: list[_GreenPhaseInfo] = []
        self._current_green_idx = 0
        self._pending_green_idx: int | None = None
        self._yellow_remaining = 0
        self._steps_since_decision = 0

    def _initialize(self, conn: Any) -> None:
        """Discover the target TLS, green phases, and controlled lane mappings."""
        tls_ids = list(conn.trafficlight.getIDList())
        if not tls_ids:
            raise RuntimeError("No traffic lights found in the active SUMO simulation.")

        if self.tls_id is None:
            self.tls_id = "B1" if "B1" in tls_ids else tls_ids[0]
        elif self.tls_id not in tls_ids:
            raise ValueError(
                f"Configured tls_id '{self.tls_id}' not found in simulation TLS IDs: {tls_ids}"
            )

        logics = conn.trafficlight.getAllProgramLogics(self.tls_id)
        if not logics:
            raise RuntimeError(f"No program logics found for traffic light '{self.tls_id}'.")

        active_program = conn.trafficlight.getProgram(self.tls_id)
        logic = next((lg for lg in logics if lg.programID == active_program), logics[0])
        self._program_id = str(logic.programID)
        controlled_links = conn.trafficlight.getControlledLinks(self.tls_id)

        green_phases: list[_GreenPhaseInfo] = []
        for idx, phase in enumerate(logic.phases):
            state = str(phase.state)
            is_yellow = "y" in state or "Y" in state
            is_green = (not is_yellow) and ("G" in state or "g" in state)
            if not is_green:
                continue

            in_lanes: list[str] = []
            out_lanes: list[str] = []
            for sig_idx, char in enumerate(state):
                if char not in ("G", "g") or sig_idx >= len(controlled_links):
                    continue
                for link in controlled_links[sig_idx]:
                    if not link:
                        continue
                    in_lane, out_lane = link[0], link[1]
                    if in_lane:
                        in_lanes.append(in_lane)
                    if out_lane:
                        out_lanes.append(out_lane)

            green_phases.append(
                _GreenPhaseInfo(
                    phase_index=idx,
                    state=state,
                    in_lanes=tuple(dict.fromkeys(in_lanes)),
                    out_lanes=tuple(dict.fromkeys(out_lanes)),
                )
            )

        if not green_phases:
            raise RuntimeError(f"No green phases found for traffic light '{self.tls_id}'.")

        self._green_phases = green_phases
        self._current_green_idx = 0
        self._pending_green_idx = None
        self._yellow_remaining = 0
        self._steps_since_decision = 0

        first = self._green_phases[0]
        conn.trafficlight.setPhase(self.tls_id, first.phase_index)
        conn.trafficlight.setPhaseDuration(self.tls_id, float(self.decision_interval + 100))
        self._initialized = True

    def _compute_pressure(self, phase: _GreenPhaseInfo, conn: Any) -> int:
        """Compute Max-Pressure score for a green phase."""
        incoming_halted = sum(
            int(conn.lane.getLastStepHaltingNumber(lane_id)) for lane_id in phase.in_lanes
        )
        outgoing_halted = sum(
            int(conn.lane.getLastStepHaltingNumber(lane_id)) for lane_id in phase.out_lanes
        )
        return incoming_halted - outgoing_halted

    @staticmethod
    def _build_yellow_state(green_state: str) -> str:
        """Convert active green signals ('G'/'g') in a phase state to yellow ('y')."""
        return "".join("y" if ch in ("G", "g") else ch for ch in green_state)

    def step(self, sim_step: int, conn: Any) -> bool:
        """Advance the Max-Pressure controller by one simulation step.

        Args:
            sim_step: Current simulation step index (0-based).
            conn: Active ``libsumo`` or ``traci`` connection module.

        Returns:
            ``True`` when a green-to-yellow phase switch occurs, else ``False``.
        """
        _ = sim_step
        if not self._initialized:
            self._initialize(conn)

        # Handle active yellow clearance transition
        if self._yellow_remaining > 0:
            self._yellow_remaining -= 1
            if self._yellow_remaining == 0 and self._pending_green_idx is not None:
                self._current_green_idx = self._pending_green_idx
                self._pending_green_idx = None
                target = self._green_phases[self._current_green_idx]
                conn.trafficlight.setProgram(self.tls_id, self._program_id)
                conn.trafficlight.setPhase(self.tls_id, target.phase_index)
                conn.trafficlight.setPhaseDuration(self.tls_id, float(self.decision_interval + 100))
                self._steps_since_decision = 0
            return False

        self._steps_since_decision += 1
        if self._steps_since_decision < self.decision_interval:
            return False

        self._steps_since_decision = 0

        # Evaluate pressure across all green phases; prefer current phase on ties
        best_idx = self._current_green_idx
        best_pressure = self._compute_pressure(self._green_phases[best_idx], conn)

        for idx, phase in enumerate(self._green_phases):
            pressure = self._compute_pressure(phase, conn)
            if pressure > best_pressure:
                best_pressure = pressure
                best_idx = idx

        if best_idx == self._current_green_idx:
            conn.trafficlight.setPhaseDuration(self.tls_id, float(self.decision_interval + 100))
            return False

        # Trigger yellow clearance before switching to best_idx
        current_state = self._green_phases[self._current_green_idx].state
        yellow_state = self._build_yellow_state(current_state)
        conn.trafficlight.setRedYellowGreenState(self.tls_id, yellow_state)
        conn.trafficlight.setPhaseDuration(self.tls_id, float(self.yellow_duration + 10))
        self._pending_green_idx = best_idx
        self._yellow_remaining = self.yellow_duration
        return True
