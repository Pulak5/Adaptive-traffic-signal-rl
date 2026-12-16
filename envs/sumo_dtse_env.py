"""Single-intersection SUMO Gymnasium environment with DTSE observations."""

from __future__ import annotations

import itertools
import os
import sys
from pathlib import Path
from typing import Any
import uuid

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from envs.dtse_builder import DTSEExtractor

try:
    import traci  # type: ignore[import-not-found]
except ImportError:
    traci = None

_LABEL_COUNTER = itertools.count(1)


class DTSESingleIntersectionEnv(gym.Env):
    """Single-intersection Gymnasium env exposing DTSE + macroscopic telemetry."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        sumocfg_path: str = "nets/1x1/single.sumocfg",
        route_file: str | None = None,
        decision_interval: int = 5,
        yellow_duration: int = 3,
        max_steps: int = 3600,
        segment_length: float = 75.0,
        cell_length: float = 5.0,
        max_lane_capacity: int = 30,
        reward_mode: str = "fair_hybrid",
        use_gui: bool = False,
        use_libsumo: bool = True,
    ) -> None:
        """Initialize the DTSE single-intersection environment.

        Args:
            sumocfg_path: Path to the ``.sumocfg`` configuration file.
            route_file: Optional route file path overriding ``sumocfg_path``.
            decision_interval: Decision interval in seconds.
            yellow_duration: Mandatory yellow clearance duration in seconds.
            max_steps: Episode horizon in simulation seconds.
            segment_length: Upstream DTSE distance in meters.
            cell_length: DTSE cell size in meters.
            max_lane_capacity: Normalization denominator for macroscopic lane counts.
            reward_mode: ``"fair_hybrid"`` (ours) or ``"paper_delay"`` (Genders 2016).
            use_gui: If ``True``, launch ``sumo-gui`` via ``traci``.
            use_libsumo: If ``True`` (and ``use_gui=False``), lazy-import ``libsumo``.
        """
        super().__init__()

        if decision_interval <= yellow_duration:
            raise ValueError("decision_interval must be greater than yellow_duration.")
        if reward_mode not in ("fair_hybrid", "paper_delay"):
            raise ValueError(f"Unsupported reward_mode '{reward_mode}'.")

        self.sumocfg_path = Path(sumocfg_path)
        self.route_file = Path(route_file) if route_file is not None else None
        self.decision_interval = decision_interval
        self.yellow_duration = yellow_duration
        self.max_steps = max_steps
        self.reward_mode = reward_mode
        self.use_gui = use_gui
        self.use_libsumo = use_libsumo

        self.dtse = DTSEExtractor(
            segment_length=segment_length,
            cell_length=cell_length,
            max_lane_capacity=max_lane_capacity,
        )

        self._label = f"dtse_{next(_LABEL_COUNTER)}_{uuid.uuid4().hex[:6]}"
        self.conn: Any = None
        self._libsumo_active = False
        self.tls_id: str | None = None
        self._program_id = "0"
        self._green_phases: list[tuple[int, str]] = []
        self._incoming_lanes: list[str] = []

        self.sim_step = 0
        self.current_green_phase_idx = 0
        self._total_throughput = 0
        self._phase_switches = 0
        self._vehicle_depart_steps: dict[str, int] = {}
        self._vehicle_waiting_times: dict[str, float] = {}
        self._completed_travel_times: list[float] = []
        self._step_queue_lengths: list[int] = []

        self._discover_network()

    @property
    def num_lanes(self) -> int:
        """Number of controlled incoming lanes."""
        return len(self._incoming_lanes)

    @property
    def num_phases(self) -> int:
        """Number of discrete green phases."""
        return len(self._green_phases)

    def _build_sumo_args(self, seed: int | None = None) -> list[str]:
        args = [
            "-c",
            str(self.sumocfg_path),
            "--no-step-log",
            "true",
            "--no-warnings",
            "true",
        ]
        if self.route_file is not None:
            args.extend(["-r", str(self.route_file)])
        if seed is not None:
            args.extend(["--seed", str(seed)])
        return args

    def _open_sumo(self, seed: int | None = None) -> Any:
        if not self.sumocfg_path.exists():
            raise FileNotFoundError(f"SUMO config file not found: {self.sumocfg_path}")
        if self.route_file is not None and not self.route_file.exists():
            raise FileNotFoundError(f"SUMO route file not found: {self.route_file}")

        sumo_args = self._build_sumo_args(seed=seed)
        use_traci = self.use_gui or (not self.use_libsumo)

        if not use_traci:
            sumo_tools_paths = [p for p in sys.path if p.rstrip("/").endswith("sumo/tools")]
            if sumo_tools_paths:
                sys.path = [p for p in sys.path if p not in sumo_tools_paths] + sumo_tools_paths
            try:
                import libsumo  # type: ignore[import-not-found]
            except ImportError:
                libsumo = None

            if libsumo is not None:
                sumo_cmd = ["sumo", *sumo_args]
                if self._libsumo_active:
                    libsumo.load(sumo_cmd[1:])
                else:
                    libsumo.start(sumo_cmd)
                    self._libsumo_active = True
                return libsumo

        if traci is None:
            raise ImportError("Neither 'libsumo' nor 'traci' could be imported.")
        binary = "sumo-gui" if self.use_gui else "sumo"
        self._close_sumo()
        self._label = f"dtse_{next(_LABEL_COUNTER)}_{uuid.uuid4().hex[:8]}"
        traci.start([binary, *sumo_args], label=self._label)
        return traci.getConnection(self._label)

    def _discover_network(self) -> None:
        conn = self._open_sumo(seed=42)
        try:
            self.conn = conn
            self._extract_tls_metadata(conn)
        finally:
            if self.use_gui or (not self.use_libsumo) or (not self._libsumo_active):
                self._close_sumo()

    def _extract_tls_metadata(self, conn: Any) -> None:
        tls_ids = list(conn.trafficlight.getIDList())
        if not tls_ids:
            raise RuntimeError("No traffic lights found in the SUMO network.")

        self.tls_id = "B1" if "B1" in tls_ids else tls_ids[0]
        logics = conn.trafficlight.getAllProgramLogics(self.tls_id)
        active_program = conn.trafficlight.getProgram(self.tls_id)
        logic = next((lg for lg in logics if lg.programID == active_program), logics[0])
        self._program_id = str(logic.programID)

        green_phases: list[tuple[int, str]] = []
        for idx, phase in enumerate(logic.phases):
            state = str(phase.state)
            is_yellow = "y" in state or "Y" in state
            is_green = (not is_yellow) and ("G" in state or "g" in state)
            if is_green:
                green_phases.append((idx, state))

        self._green_phases = green_phases
        self._incoming_lanes = list(dict.fromkeys(conn.trafficlight.getControlledLanes(self.tls_id)))

        obs_dim = (
            2 * self.num_lanes * self.dtse.num_cells
            + self.num_lanes * 2
            + self.num_phases
        )
        self.action_space = spaces.Discrete(self.num_phases)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )

    def _get_observation(self) -> np.ndarray:
        assert self.conn is not None
        presence, speed, macro = self.dtse.extract(self.conn, self._incoming_lanes)
        phase_oh = np.zeros(self.num_phases, dtype=np.float32)
        phase_oh[self.current_green_phase_idx] = 1.0
        return self.dtse.flatten_dtse(presence, speed, phase_oh, macro=macro)

    def _get_wait_stats(self) -> tuple[float, float]:
        """Return (total_waiting_time, max_vehicle_waiting_time) across active vehicles."""
        assert self.conn is not None
        waits = [
            float(self.conn.vehicle.getAccumulatedWaitingTime(vid))
            for vid in self.conn.vehicle.getIDList()
        ]
        if not waits:
            return 0.0, 0.0
        return float(sum(waits)), float(max(waits))

    def _get_total_queue(self) -> int:
        assert self.conn is not None
        return int(
            sum(
                int(self.conn.lane.getLastStepHaltingNumber(lid))
                for lid in self._incoming_lanes
            )
        )

    @staticmethod
    def _build_yellow_state(green_state: str) -> str:
        return "".join("y" if ch in ("G", "g") else ch for ch in green_state)

    def _advance_ticks(self, num_ticks: int) -> None:
        assert self.conn is not None
        for _ in range(num_ticks):
            if self.sim_step >= self.max_steps:
                break
            current_tick = self.sim_step
            self.conn.simulationStep()
            self.sim_step += 1

            for vid in self.conn.vehicle.getIDList():
                if vid not in self._vehicle_depart_steps:
                    self._vehicle_depart_steps[vid] = current_tick
                acc_wait = float(self.conn.vehicle.getAccumulatedWaitingTime(vid))
                prev_wait = self._vehicle_waiting_times.get(vid, 0.0)
                if acc_wait > prev_wait:
                    self._vehicle_waiting_times[vid] = acc_wait
                else:
                    self._vehicle_waiting_times.setdefault(vid, prev_wait)

            self._step_queue_lengths.append(self._get_total_queue())

            arrived_ids = list(self.conn.simulation.getArrivedIDList())
            self._total_throughput += len(arrived_ids)
            for vid in arrived_ids:
                depart_step = self._vehicle_depart_steps.get(vid)
                if depart_step is not None:
                    self._completed_travel_times.append(float(current_tick - depart_step))

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        _ = options
        super().reset(seed=seed)
        if self.use_gui or (not self.use_libsumo) or (not self._libsumo_active):
            self.close()

        sumo_seed = int(seed) if seed is not None else 42
        self.conn = self._open_sumo(seed=sumo_seed)

        self.sim_step = 0
        self.current_green_phase_idx = 0
        self._total_throughput = 0
        self._phase_switches = 0
        self._vehicle_depart_steps = {}
        self._vehicle_waiting_times = {}
        self._completed_travel_times = []
        self._step_queue_lengths = []

        assert self.tls_id is not None
        first_phase_idx, _ = self._green_phases[0]
        self.conn.trafficlight.setPhase(self.tls_id, first_phase_idx)
        self.conn.trafficlight.setPhaseDuration(self.tls_id, float(self.decision_interval + 100))

        return self._get_observation(), {
            "waiting_time": 0.0,
            "queue_length": 0,
            "throughput": 0,
            "phase_switches": 0,
        }

    def step(
        self, action: int | np.integer
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.conn is None or self.tls_id is None:
            raise RuntimeError("Environment must be reset before calling step().")

        act = int(action)
        prev_wait, _ = self._get_wait_stats()
        switched = 0.0

        if act != self.current_green_phase_idx:
            switched = 1.0
            _, curr_state = self._green_phases[self.current_green_phase_idx]
            yellow_state = self._build_yellow_state(curr_state)
            self.conn.trafficlight.setRedYellowGreenState(self.tls_id, yellow_state)
            self.conn.trafficlight.setPhaseDuration(self.tls_id, float(self.yellow_duration + 10))
            self._phase_switches += 1
            self._advance_ticks(self.yellow_duration)

            self.current_green_phase_idx = act
            target_phase_idx, _ = self._green_phases[act]
            self.conn.trafficlight.setProgram(self.tls_id, self._program_id)
            self.conn.trafficlight.setPhase(self.tls_id, target_phase_idx)
            self.conn.trafficlight.setPhaseDuration(
                self.tls_id, float(self.decision_interval + 100)
            )
            self._advance_ticks(self.decision_interval - self.yellow_duration)
        else:
            self.conn.trafficlight.setPhaseDuration(
                self.tls_id, float(self.decision_interval + 100)
            )
            self._advance_ticks(self.decision_interval)

        curr_wait, max_veh_wait = self._get_wait_stats()
        total_queue = self._get_total_queue()

        if self.reward_mode == "fair_hybrid":
            reward = (
                (prev_wait - curr_wait) / 100.0
                - 0.01 * total_queue
                - 0.03 * switched
                - 0.005 * (max_veh_wait / 60.0)
            )
        else:
            reward = (prev_wait - curr_wait) / 100.0

        obs = self._get_observation()
        terminated = False
        truncated = self.sim_step >= self.max_steps
        info = {
            "waiting_time": float(curr_wait),
            "queue_length": int(total_queue),
            "throughput": int(self._total_throughput),
            "phase_switches": int(self._phase_switches),
        }
        return obs, float(reward), terminated, truncated, info

    def get_episode_kpis(self) -> dict[str, float | int]:
        """Return episode-level KPIs matching SingleIntersectionEnv."""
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
            "total_throughput": int(self._total_throughput),
            "avg_travel_time": round(avg_travel_time, 4),
            "phase_switches": int(self._phase_switches),
            "total_steps": int(self.sim_step),
        }

    def _close_sumo(self) -> None:
        """Idempotently close any active SUMO/TraCI connection for this instance."""
        label = getattr(self, "_label", None)
        conn = getattr(self, "conn", None)
        self.conn = None
        self._libsumo_active = False

        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

        if label and traci is not None:
            try:
                import traci.main  # type: ignore[import-not-found]

                mods = (traci, traci.main)
            except Exception:
                mods = (traci,)
            for mod in mods:
                conns = getattr(mod, "_connections", None)
                if isinstance(conns, dict) and label in conns:
                    try:
                        traci.switch(label)
                        traci.close()
                    except Exception:
                        pass
                    conns.pop(label, None)

    def close(self) -> None:
        """Close the active SUMO connection safely."""
        self._close_sumo()

    def __del__(self) -> None:
        """Ensure SUMO connection is cleaned up on garbage collection."""
        self._close_sumo()
