"""Fixed-time traffic signal controller for SUMO intersections."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class _PhaseSpec:
    """Internal representation of a SUMO traffic light phase."""

    index: int
    state: str
    duration: int
    is_green: bool
    is_yellow: bool


class FixedTimeController:
    """Deterministic fixed-time traffic signal controller.

    Inspects the active SUMO traffic light program logic at runtime and cycles
    through its green, yellow, and optional all-red phases using configured
    durations.
    """

    def __init__(
        self,
        green_duration: int = 30,
        yellow_duration: int = 3,
        all_red_duration: int = 2,
        tls_id: str | None = None,
    ) -> None:
        """Initialize the fixed-time controller.

        Args:
            green_duration: Duration in simulation steps for each green phase.
            yellow_duration: Duration in simulation steps for each yellow phase.
            all_red_duration: Duration in simulation steps for any all-red phase
                present in the SUMO program logic.
            tls_id: Optional traffic light ID to control. If omitted, selects
                ``"B1"`` when present or the first available traffic light ID.
        """
        if green_duration <= 0:
            raise ValueError("green_duration must be a positive integer.")
        if yellow_duration <= 0:
            raise ValueError("yellow_duration must be a positive integer.")
        if all_red_duration < 0:
            raise ValueError("all_red_duration must be non-negative.")

        self.green_duration = green_duration
        self.yellow_duration = yellow_duration
        self.all_red_duration = all_red_duration
        self.tls_id = tls_id

        self._initialized = False
        self._schedule: list[_PhaseSpec] = []
        self._schedule_pos = 0
        self._elapsed_in_phase = 0

    def _initialize(self, conn: Any) -> None:
        """Discover the target traffic light and build its phase schedule."""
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

        schedule: list[_PhaseSpec] = []
        for idx, phase in enumerate(logic.phases):
            state = str(phase.state)
            is_yellow = "y" in state or "Y" in state
            is_green = (not is_yellow) and ("G" in state or "g" in state)

            if is_green:
                duration = self.green_duration
            elif is_yellow:
                duration = self.yellow_duration
            else:
                duration = (
                    self.all_red_duration
                    if self.all_red_duration > 0
                    else max(1, int(round(phase.duration)))
                )

            schedule.append(
                _PhaseSpec(
                    index=idx,
                    state=state,
                    duration=duration,
                    is_green=is_green,
                    is_yellow=is_yellow,
                )
            )

        if not schedule:
            raise RuntimeError(f"Traffic light '{self.tls_id}' has an empty phase list.")

        self._schedule = schedule
        self._schedule_pos = 0
        self._elapsed_in_phase = 0

        first = self._schedule[0]
        conn.trafficlight.setPhase(self.tls_id, first.index)
        conn.trafficlight.setPhaseDuration(self.tls_id, float(first.duration))
        self._initialized = True

    def step(self, sim_step: int, conn: Any) -> bool:
        """Advance the controller by one simulation step.

        Args:
            sim_step: Current simulation step index (0-based).
            conn: Active ``libsumo`` or ``traci`` connection module.

        Returns:
            ``True`` when a green-to-yellow phase switch occurs, else ``False``.
        """
        _ = sim_step  # Step timing is tracked via elapsed steps in the active phase.
        if not self._initialized:
            self._initialize(conn)

        self._elapsed_in_phase += 1
        current = self._schedule[self._schedule_pos]

        if self._elapsed_in_phase < current.duration:
            return False

        next_pos = (self._schedule_pos + 1) % len(self._schedule)
        next_phase = self._schedule[next_pos]

        conn.trafficlight.setPhase(self.tls_id, next_phase.index)
        conn.trafficlight.setPhaseDuration(self.tls_id, float(next_phase.duration))

        switched_green_to_yellow = current.is_green and next_phase.is_yellow
        self._schedule_pos = next_pos
        self._elapsed_in_phase = 0
        return switched_green_to_yellow
