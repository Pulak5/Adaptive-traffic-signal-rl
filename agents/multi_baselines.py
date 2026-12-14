"""Multi-intersection Fixed-Time and Max-Pressure baseline policies."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from envs.sumo_multi_env import MultiIntersectionEnv


class MultiFixedTimePolicy:
    """Cyclic fixed-time policy across all intersections with optional green-wave offset."""

    def __init__(
        self,
        green_duration: int = 30,
        decision_interval: int = 5,
        green_wave_offset: bool = True,
    ) -> None:
        """Initialize the multi-intersection fixed-time policy.

        Args:
            green_duration: Target green phase duration in seconds.
            decision_interval: Environment decision interval in seconds.
            green_wave_offset: If ``True``, offset initial phase timers by
                manhattan grid coordinate to encourage arterial progression.
        """
        self.steps_per_phase = max(1, green_duration // decision_interval)
        self.green_wave_offset = green_wave_offset
        self._step_counter = 0
        self._offsets: dict[str, int] | None = None

    def reset(self) -> None:
        """Reset internal step counter and cached coordinate offsets."""
        self._step_counter = 0
        self._offsets = None

    def _init_offsets(self, env: MultiIntersectionEnv) -> dict[str, int]:
        """Compute per-junction phase step offsets from (x, y) coordinates."""
        if not self.green_wave_offset or not env._positions:
            return {tid: 0 for tid in env.possible_agents}
        min_x = min(pos[0] for pos in env._positions.values())
        min_y = min(pos[1] for pos in env._positions.values())
        offsets: dict[str, int] = {}
        for tid in env.possible_agents:
            x, y = env._positions[tid]
            grid_hops = int(round(((x - min_x) + (y - min_y)) / 250.0))
            offsets[tid] = (grid_hops * 2) % (self.steps_per_phase * 2)
        return offsets

    def predict(self, env: MultiIntersectionEnv) -> dict[str, int]:
        """Return fixed-time green phase actions for all active agents."""
        if self._offsets is None:
            self._offsets = self._init_offsets(env)

        actions: dict[str, int] = {}
        for tid in env.agents:
            n_phases = len(env._green_phases[tid])
            shifted = self._step_counter + self._offsets.get(tid, 0)
            actions[tid] = (shifted // self.steps_per_phase) % n_phases

        self._step_counter += 1
        return actions


class MultiMaxPressurePolicy:
    """Decentralized Max-Pressure policy across all intersections."""

    def reset(self) -> None:
        """Reset policy state (stateless)."""

    def predict(self, env: MultiIntersectionEnv) -> dict[str, int]:
        """Select the highest-pressure green phase independently per intersection."""
        assert env.conn is not None
        actions: dict[str, int] = {}

        for tid in env.agents:
            curr_idx = env._current_green_idx[tid]
            phase_links = env._phase_links[tid]
            best_idx = curr_idx
            best_pressure = self._phase_pressure(env.conn, phase_links[curr_idx])

            for idx, links in enumerate(phase_links):
                pressure = self._phase_pressure(env.conn, links)
                if pressure > best_pressure:
                    best_pressure = pressure
                    best_idx = idx

            actions[tid] = best_idx

        return actions

    @staticmethod
    def _phase_pressure(
        conn: object, links: tuple[tuple[str, ...], tuple[str, ...]]
    ) -> int:
        """Compute incoming minus outgoing halted vehicles for one phase."""
        in_lanes, out_lanes = links
        in_halted = sum(int(conn.lane.getLastStepHaltingNumber(l)) for l in in_lanes)  # type: ignore[attr-defined]
        out_halted = sum(int(conn.lane.getLastStepHaltingNumber(l)) for l in out_lanes)  # type: ignore[attr-defined]
        return in_halted - out_halted
