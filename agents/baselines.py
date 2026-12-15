"""Gymnasium-compatible Fixed-Time and Max-Pressure policy wrappers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from envs.sumo_single_env import SingleIntersectionEnv


class FixedTimePolicy:
    """Cyclic Fixed-Time policy compatible with SingleIntersectionEnv."""

    def __init__(
        self,
        env: SingleIntersectionEnv,
        green_duration: int = 30,
    ) -> None:
        """Initialize the cyclic fixed-time policy.

        Args:
            env: Active ``SingleIntersectionEnv`` instance.
            green_duration: Target green phase duration in seconds.
        """
        self.env = env
        self.steps_per_phase = max(1, green_duration // env.decision_interval)
        self.num_phases = int(env.action_space.n)
        self._step = 0

    def predict(self, obs: np.ndarray) -> int:
        """Return the deterministic cyclic green phase index."""
        _ = obs
        act = (self._step // self.steps_per_phase) % self.num_phases
        self._step += 1
        return act


class MaxPressurePolicy:
    """Max-Pressure backpressure policy compatible with SingleIntersectionEnv."""

    def __init__(self, env: SingleIntersectionEnv) -> None:
        """Initialize the Max-Pressure policy.

        Args:
            env: Active ``SingleIntersectionEnv`` instance.
        """
        self.env = env
        self._phase_links: list[tuple[tuple[str, ...], tuple[str, ...]]] | None = None

    def _init_links(self, conn: Any) -> None:
        """Extract incoming and outgoing lane sets for each green phase."""
        assert self.env.tls_id is not None
        controlled_links = conn.trafficlight.getControlledLinks(self.env.tls_id)
        phase_links: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

        for _, state in self.env._green_phases:
            in_lanes: list[str] = []
            out_lanes: list[str] = []
            for sig_idx, ch in enumerate(state):
                if ch not in ("G", "g") or sig_idx >= len(controlled_links):
                    continue
                for link in controlled_links[sig_idx]:
                    if not link:
                        continue
                    if link[0]:
                        in_lanes.append(link[0])
                    if link[1]:
                        out_lanes.append(link[1])
            phase_links.append(
                (tuple(dict.fromkeys(in_lanes)), tuple(dict.fromkeys(out_lanes)))
            )

        self._phase_links = phase_links

    @staticmethod
    def _pressure(conn: Any, links: tuple[tuple[str, ...], tuple[str, ...]]) -> int:
        in_lanes, out_lanes = links
        in_halted = sum(int(conn.lane.getLastStepHaltingNumber(l)) for l in in_lanes)
        out_halted = sum(int(conn.lane.getLastStepHaltingNumber(l)) for l in out_lanes)
        return in_halted - out_halted

    def predict(self, obs: np.ndarray) -> int:
        """Select the green phase with maximum incoming-minus-outgoing queue pressure."""
        _ = obs
        conn = self.env.conn
        if conn is None:
            raise RuntimeError("Environment must be reset before calling predict().")
        if self._phase_links is None:
            self._init_links(conn)

        assert self._phase_links is not None
        best_idx = self.env.current_green_phase_idx
        best_p = self._pressure(conn, self._phase_links[best_idx])

        for idx, links in enumerate(self._phase_links):
            p = self._pressure(conn, links)
            if p > best_p:
                best_p = p
                best_idx = idx

        return best_idx
