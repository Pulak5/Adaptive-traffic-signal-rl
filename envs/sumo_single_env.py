"""Gymnasium environment for single-intersection SUMO traffic signal control."""

from __future__ import annotations

from pathlib import Path
import itertools
import os
import sys
from typing import Any
import uuid

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from envs.reward_functions import diff_waiting_time_reward, negative_queue_reward

try:
    import traci  # type: ignore[import-not-found]
except ImportError:
    traci = None

_LABEL_COUNTER = itertools.count(1)


class SingleIntersectionEnv(gym.Env):
    """Single-intersection Gymnasium environment backed by SUMO (libsumo/traci)."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        sumocfg_path: str = "nets/1x1/single.sumocfg",
        route_file: str | None = None,
        decision_interval: int = 5,
        yellow_duration: int = 3,
        max_steps: int = 3600,
        max_lane_capacity: int = 30,
        use_gui: bool = False,
        reward_type: str = "diff_wait",
        use_libsumo: bool = True,
    ) -> None:
        """Initialize the single-intersection SUMO RL environment.

        Args:
            sumocfg_path: Path to the ``.sumocfg`` configuration file.
            route_file: Optional route file path overriding ``sumocfg_path``.
            decision_interval: Simulation seconds per RL decision step.
            yellow_duration: Yellow clearance duration in seconds on phase switch.
            max_steps: Episode horizon in simulation seconds.
            max_lane_capacity: Normalization denominator for lane vehicle counts.
            use_gui: If ``True``, launch ``sumo-gui`` via ``traci``. Otherwise
                prefer headless ``libsumo`` with fallback to ``traci``.
            reward_type: Reward function identifier (``"diff_wait"`` or ``"neg_queue"``).
        """
        super().__init__()

        if decision_interval <= yellow_duration:
            raise ValueError(
                f"decision_interval ({decision_interval}) must be greater than "
                f"yellow_duration ({yellow_duration})."
            )
        if yellow_duration <= 0:
            raise ValueError("yellow_duration must be a positive integer.")
        if max_steps <= 0:
            raise ValueError("max_steps must be a positive integer.")
        if max_lane_capacity <= 0:
            raise ValueError("max_lane_capacity must be a positive integer.")
        if reward_type not in ("diff_wait", "neg_queue"):
            raise ValueError(
                f"Unsupported reward_type '{reward_type}'. Use 'diff_wait' or 'neg_queue'."
            )

        self.sumocfg_path = Path(sumocfg_path)
        self.route_file = Path(route_file) if route_file is not None else None
        self.decision_interval = decision_interval
        self.yellow_duration = yellow_duration
        self.max_steps = max_steps
        self.max_lane_capacity = max_lane_capacity
        self.use_gui = use_gui
        self.reward_type = reward_type
        self.use_libsumo = use_libsumo

        self._label = f"single_{next(_LABEL_COUNTER)}_{uuid.uuid4().hex[:6]}"
        self.conn: Any = None
        self._libsumo_active = False
        self.tls_id: str | None = None
        self._program_id: str = "0"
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

        # Dynamically discover TLS, green phases, and controlled lanes so
        # action_space and observation_space are populated before check_env/reset.
        self._discover_network()

    def _build_sumo_args(self, seed: int | None = None) -> list[str]:
        """Build SUMO command-line arguments."""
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
        """Open a SUMO connection via libsumo or traci."""
        if not self.sumocfg_path.exists():
            raise FileNotFoundError(f"SUMO config file not found: {self.sumocfg_path}")
        if self.route_file is not None and not self.route_file.exists():
            raise FileNotFoundError(f"SUMO route file not found: {self.route_file}")

        sumo_args = self._build_sumo_args(seed=seed)
        use_traci = self.use_gui or (not self.use_libsumo)

        if not use_traci:
            # Lazy-import libsumo only when use_libsumo=True so C++ libs are
            # never loaded into processes using traci (e.g., DQN/PPO).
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
            raise ImportError(
                "Neither 'libsumo' nor 'traci' could be imported. "
                "Ensure SUMO and its Python bindings are installed."
            )
        binary = "sumo-gui" if self.use_gui else "sumo"
        sumo_cmd = [binary, *sumo_args]
        self._close_sumo()
        self._label = f"single_{next(_LABEL_COUNTER)}_{uuid.uuid4().hex[:8]}"
        traci.start(sumo_cmd, label=self._label)
        return traci.getConnection(self._label)

    def _discover_network(self) -> None:
        """Connect to SUMO to discover TLS phases, lanes, and spaces."""
        conn = self._open_sumo(seed=42)
        try:
            self.conn = conn
            self._extract_tls_metadata(conn)
        finally:
            if self.use_gui or (not self.use_libsumo) or (not self._libsumo_active):
                self._close_sumo()

    def _extract_tls_metadata(self, conn: Any) -> None:
        """Extract TLS ID, green phases, incoming lanes, and Gym spaces."""
        tls_ids = list(conn.trafficlight.getIDList())
        if not tls_ids:
            raise RuntimeError("No traffic lights found in the SUMO network.")

        self.tls_id = "B1" if "B1" in tls_ids else tls_ids[0]
        logics = conn.trafficlight.getAllProgramLogics(self.tls_id)
        if not logics:
            raise RuntimeError(f"No program logics found for traffic light '{self.tls_id}'.")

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

        if not green_phases:
            raise RuntimeError(f"No green phases found for traffic light '{self.tls_id}'.")

        controlled_lanes = list(dict.fromkeys(conn.trafficlight.getControlledLanes(self.tls_id)))
        if not controlled_lanes:
            raise RuntimeError(f"No controlled lanes found for traffic light '{self.tls_id}'.")

        self._green_phases = green_phases
        self._incoming_lanes = controlled_lanes

        num_green_phases = len(self._green_phases)
        num_lanes = len(self._incoming_lanes)
        self.action_space = spaces.Discrete(num_green_phases)
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(num_lanes * 2 + num_green_phases,),
            dtype=np.float32,
        )

    def _get_observation(self) -> np.ndarray:
        """Build normalized observation vector for the current SUMO state."""
        assert self.conn is not None
        halted_norm = [
            float(self.conn.lane.getLastStepHaltingNumber(lane_id)) / self.max_lane_capacity
            for lane_id in self._incoming_lanes
        ]
        total_norm = [
            float(self.conn.lane.getLastStepVehicleNumber(lane_id)) / self.max_lane_capacity
            for lane_id in self._incoming_lanes
        ]
        phase_one_hot = [0.0] * len(self._green_phases)
        phase_one_hot[self.current_green_phase_idx] = 1.0

        obs = np.array(halted_norm + total_norm + phase_one_hot, dtype=np.float32)
        return np.clip(obs, 0.0, 1.0)

    def _get_total_waiting_time(self) -> float:
        """Compute total accumulated waiting time across active vehicles."""
        assert self.conn is not None
        return float(
            sum(
                float(self.conn.vehicle.getAccumulatedWaitingTime(veh_id))
                for veh_id in self.conn.vehicle.getIDList()
            )
        )

    def _get_total_queue_length(self) -> int:
        """Compute total halted vehicles across controlled incoming lanes."""
        assert self.conn is not None
        return int(
            sum(
                int(self.conn.lane.getLastStepHaltingNumber(lane_id))
                for lane_id in self._incoming_lanes
            )
        )

    @staticmethod
    def _build_yellow_state(green_state: str) -> str:
        """Convert active green signals ('G'/'g') in a phase state to yellow ('y')."""
        return "".join("y" if ch in ("G", "g") else ch for ch in green_state)

    def _advance_ticks(self, num_ticks: int) -> None:
        """Advance SUMO by ``num_ticks`` steps, respecting ``max_steps``."""
        assert self.conn is not None
        for _ in range(num_ticks):
            if self.sim_step >= self.max_steps:
                break
            current_tick = self.sim_step
            self.conn.simulationStep()
            self.sim_step += 1

            for veh_id in self.conn.vehicle.getIDList():
                if veh_id not in self._vehicle_depart_steps:
                    self._vehicle_depart_steps[veh_id] = current_tick
                acc_wait = float(self.conn.vehicle.getAccumulatedWaitingTime(veh_id))
                prev_wait = self._vehicle_waiting_times.get(veh_id, 0.0)
                if acc_wait > prev_wait:
                    self._vehicle_waiting_times[veh_id] = acc_wait
                else:
                    self._vehicle_waiting_times.setdefault(veh_id, prev_wait)

            self._step_queue_lengths.append(self._get_total_queue_length())

            arrived_ids = list(self.conn.simulation.getArrivedIDList())
            self._total_throughput += len(arrived_ids)
            for veh_id in arrived_ids:
                depart_step = self._vehicle_depart_steps.get(veh_id)
                if depart_step is not None:
                    self._completed_travel_times.append(float(current_tick - depart_step))

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the SUMO simulation and return initial observation and info."""
        _ = options
        super().reset(seed=seed)
        if self.use_gui or (not self.use_libsumo) or (not self._libsumo_active):
            self.close()

        sumo_seed = int(seed) if seed is not None else 42
        self.conn = self._open_sumo(seed=sumo_seed)
        if not self._green_phases or not self._incoming_lanes:
            self._extract_tls_metadata(self.conn)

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

        obs = self._get_observation()
        info = {
            "waiting_time": 0.0,
            "queue_length": 0,
            "throughput": 0,
            "phase_switches": 0,
        }
        return obs, info

    def step(
        self, action: int | np.integer
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute one RL decision interval in the SUMO simulation."""
        if self.conn is None or self.tls_id is None:
            raise RuntimeError("Environment must be reset before calling step().")

        act = int(action)
        if not (0 <= act < len(self._green_phases)):
            raise ValueError(
                f"Invalid action {act}; expected integer in [0, {len(self._green_phases) - 1}]."
            )

        prev_wait = self._get_total_waiting_time()

        if act != self.current_green_phase_idx:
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

        curr_wait = self._get_total_waiting_time()
        total_queue = self._get_total_queue_length()

        if self.reward_type == "diff_wait":
            reward = diff_waiting_time_reward(prev_wait, curr_wait, total_queue)
        else:
            reward = negative_queue_reward(total_queue)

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
        """Return episode-level KPIs matching TrafficMetricsTracker."""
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
