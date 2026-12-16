"""Multi-intersection PettingZoo ParallelEnv backed by SUMO (libsumo/traci)."""

from __future__ import annotations

import functools
import itertools
import math
import os
import sys
from pathlib import Path
from typing import Any
import uuid

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

try:
    import traci  # type: ignore[import-not-found]
except ImportError:
    traci = None

_LABEL_COUNTER = itertools.count(1)


class MultiIntersectionEnv(ParallelEnv):
    """Multi-intersection PettingZoo ParallelEnv with neighbor-aware observations."""

    metadata = {"render_modes": ["human"], "name": "sumo_multi_intersection_v0"}

    def __init__(
        self,
        sumocfg_path: str = "nets/2x2/grid_2x2.sumocfg",
        route_file: str | None = None,
        decision_interval: int = 5,
        yellow_duration: int = 3,
        max_steps: int = 3600,
        max_lane_capacity: int = 30,
        switch_penalty: float = 0.03,
        coop_lambda: float = 0.25,
        use_gui: bool = False,
        use_libsumo: bool = True,
    ) -> None:
        """Initialize the multi-intersection SUMO environment.

        Args:
            sumocfg_path: Path to the ``.sumocfg`` configuration file.
            route_file: Optional route file path overriding ``sumocfg_path``.
            decision_interval: Simulation seconds per RL decision step.
            yellow_duration: Yellow clearance duration in seconds on phase switch.
            max_steps: Episode horizon in simulation seconds.
            max_lane_capacity: Normalization denominator for lane vehicle counts.
            switch_penalty: Penalty applied to local reward when an agent switches phase.
            coop_lambda: Weight in ``[0, 1]`` for neighbor reward coupling.
            use_gui: If ``True``, launch ``sumo-gui`` via ``traci``.
            use_libsumo: If ``True`` (and ``use_gui=False``), lazy-import and use
                in-process ``libsumo``; otherwise use subprocess ``traci``.
        """
        super().__init__()

        if decision_interval <= yellow_duration:
            raise ValueError("decision_interval must be greater than yellow_duration.")
        if yellow_duration <= 0:
            raise ValueError("yellow_duration must be a positive integer.")

        self.sumocfg_path = Path(sumocfg_path)
        self.route_file = Path(route_file) if route_file is not None else None
        self.decision_interval = decision_interval
        self.yellow_duration = yellow_duration
        self.max_steps = max_steps
        self.max_lane_capacity = max_lane_capacity
        self.switch_penalty = switch_penalty
        self.coop_lambda = coop_lambda
        self.use_gui = use_gui
        self.use_libsumo = use_libsumo

        self._label = f"multi_{next(_LABEL_COUNTER)}_{uuid.uuid4().hex[:6]}"
        self.conn: Any = None
        self._libsumo_active = False

        self.possible_agents: list[str] = []
        self.agents: list[str] = []
        self._program_ids: dict[str, str] = {}
        self._green_phases: dict[str, list[tuple[int, str]]] = {}
        self._phase_links: dict[str, list[tuple[tuple[str, ...], tuple[str, ...]]]] = {}
        self._incoming_lanes: dict[str, list[str]] = {}
        self._positions: dict[str, tuple[float, float]] = {}
        self.neighbors: dict[str, dict[str, str | None]] = {}
        self.neighbor_ids: dict[str, list[str]] = {}

        self.max_lanes = 0
        self.max_green_phases = 0
        self.local_state_dim = 0
        self.obs_dim = 0
        self.global_state_dim = 0

        self.sim_step = 0
        self._current_green_idx: dict[str, int] = {}
        self._phase_switches: dict[str, int] = {}
        self._total_throughput = 0
        self._vehicle_depart_steps: dict[str, int] = {}
        self._vehicle_waiting_times: dict[str, float] = {}
        self._completed_travel_times: list[float] = []
        self._step_queue_lengths: list[int] = []

        self._discover_network()

    def _build_sumo_args(self, seed: int | None = None) -> list[str]:
        """Build SUMO CLI arguments."""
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
        """Open a SUMO connection via lazy-imported libsumo or subprocess traci."""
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
            raise ImportError(
                "Neither 'libsumo' nor 'traci' could be imported. "
                "Ensure SUMO and its Python bindings are installed."
            )
        binary = "sumo-gui" if self.use_gui else "sumo"
        self._close_sumo()
        self._label = f"multi_{next(_LABEL_COUNTER)}_{uuid.uuid4().hex[:8]}"
        traci.start([binary, *sumo_args], label=self._label)
        return traci.getConnection(self._label)

    def _discover_network(self) -> None:
        """Discover all TLS junctions, green phases, lanes, and cardinal neighbors."""
        conn = self._open_sumo(seed=42)
        try:
            self.conn = conn
            self._extract_topology(conn)
        finally:
            if self.use_gui or (not self.use_libsumo) or (not self._libsumo_active):
                self._close_sumo()

    def _extract_topology(self, conn: Any) -> None:
        """Parse TLS junctions, phases, controlled lanes, and cardinal neighbor map."""
        tls_ids = sorted(list(conn.trafficlight.getIDList()))
        if not tls_ids:
            raise RuntimeError("No traffic lights found in the SUMO network.")

        self.possible_agents = tls_ids
        self.agents = list(tls_ids)

        for tid in tls_ids:
            logics = conn.trafficlight.getAllProgramLogics(tid)
            active_program = conn.trafficlight.getProgram(tid)
            logic = next((lg for lg in logics if lg.programID == active_program), logics[0])
            self._program_ids[tid] = str(logic.programID)

            controlled_links = conn.trafficlight.getControlledLinks(tid)
            green_phases: list[tuple[int, str]] = []
            phase_links: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

            for idx, phase in enumerate(logic.phases):
                state = str(phase.state)
                is_yellow = "y" in state or "Y" in state
                is_green = (not is_yellow) and ("G" in state or "g" in state)
                if not is_green:
                    continue
                green_phases.append((idx, state))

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

            if not green_phases:
                raise RuntimeError(f"No green phases found for TLS '{tid}'.")

            self._green_phases[tid] = green_phases
            self._phase_links[tid] = phase_links
            self._incoming_lanes[tid] = list(
                dict.fromkeys(conn.trafficlight.getControlledLanes(tid))
            )
            pos = conn.junction.getPosition(tid)
            self._positions[tid] = (float(pos[0]), float(pos[1]))

        # Build cardinal neighbor adjacency map (N, S, E, W)
        for u in tls_ids:
            ux, uy = self._positions[u]
            best: dict[str, tuple[float, str | None]] = {
                "N": (float("inf"), None),
                "S": (float("inf"), None),
                "E": (float("inf"), None),
                "W": (float("inf"), None),
            }
            for v in tls_ids:
                if u == v:
                    continue
                vx, vy = self._positions[v]
                dx, dy = vx - ux, vy - uy
                dist = math.hypot(dx, dy)
                if abs(dy) >= abs(dx):
                    cardinal = "N" if dy > 0 else "S"
                else:
                    cardinal = "E" if dx > 0 else "W"
                if dist < best[cardinal][0]:
                    best[cardinal] = (dist, v)

            self.neighbors[u] = {d: best[d][1] for d in ("N", "S", "E", "W")}
            self.neighbor_ids[u] = [
                best[d][1] for d in ("N", "S", "E", "W") if best[d][1] is not None
            ]

        self.max_lanes = max(len(v) for v in self._incoming_lanes.values())
        self.max_green_phases = max(len(v) for v in self._green_phases.values())
        self.local_state_dim = self.max_lanes * 2 + self.max_green_phases
        self.obs_dim = self.local_state_dim + 4 * (self.max_green_phases + 1)
        self.global_state_dim = len(self.possible_agents) * self.local_state_dim

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent: str) -> spaces.Space:
        """Return the observation space for an intersection agent."""
        _ = agent
        return spaces.Box(low=0.0, high=1.0, shape=(self.obs_dim,), dtype=np.float32)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent: str) -> spaces.Space:
        """Return the discrete action space for an intersection agent."""
        _ = agent
        return spaces.Discrete(self.max_green_phases)

    def _get_local_state(self, tid: str) -> np.ndarray:
        """Build padded local state vector [halted_norm, density_norm, one_hot_phase]."""
        assert self.conn is not None
        lanes = self._incoming_lanes[tid]
        halted = np.zeros(self.max_lanes, dtype=np.float32)
        density = np.zeros(self.max_lanes, dtype=np.float32)

        for i, lane_id in enumerate(lanes):
            halted[i] = float(self.conn.lane.getLastStepHaltingNumber(lane_id)) / self.max_lane_capacity
            density[i] = float(self.conn.lane.getLastStepVehicleNumber(lane_id)) / self.max_lane_capacity

        phase_oh = np.zeros(self.max_green_phases, dtype=np.float32)
        phase_oh[self._current_green_idx[tid]] = 1.0

        local = np.concatenate([halted, density, phase_oh])
        return np.clip(local, 0.0, 1.0).astype(np.float32)

    def _get_mean_halted_ratio(self, tid: str) -> float:
        """Return mean normalized halted queue ratio across incoming lanes of tid."""
        assert self.conn is not None
        lanes = self._incoming_lanes[tid]
        if not lanes:
            return 0.0
        total = sum(
            float(self.conn.lane.getLastStepHaltingNumber(lane_id)) / self.max_lane_capacity
            for lane_id in lanes
        )
        return float(np.clip(total / len(lanes), 0.0, 1.0))

    def _get_observation(self, tid: str) -> np.ndarray:
        """Build neighbor-aware observation for agent tid."""
        local = self._get_local_state(tid)
        neighbor_feats: list[np.ndarray] = []

        for cardinal in ("N", "S", "E", "W"):
            nb_id = self.neighbors[tid][cardinal]
            if nb_id is None:
                neighbor_feats.append(np.zeros(self.max_green_phases + 1, dtype=np.float32))
            else:
                nb_oh = np.zeros(self.max_green_phases, dtype=np.float32)
                nb_oh[self._current_green_idx[nb_id]] = 1.0
                nb_q = np.array([self._get_mean_halted_ratio(nb_id)], dtype=np.float32)
                neighbor_feats.append(np.concatenate([nb_oh, nb_q]))

        obs = np.concatenate([local, *neighbor_feats]).astype(np.float32)
        return np.clip(obs, 0.0, 1.0)

    def get_global_state(self) -> np.ndarray:
        """Return concatenated normalized local states across all intersections."""
        parts = [self._get_local_state(tid) for tid in self.possible_agents]
        return np.concatenate(parts).astype(np.float32)

    def _get_intersection_waiting_time(self, tid: str) -> float:
        """Sum accumulated waiting time of vehicles currently on tid's incoming lanes."""
        assert self.conn is not None
        total_wait = 0.0
        for lane_id in self._incoming_lanes[tid]:
            for veh_id in self.conn.lane.getLastStepVehicleIDs(lane_id):
                total_wait += float(self.conn.vehicle.getAccumulatedWaitingTime(veh_id))
        return total_wait

    def _get_intersection_queue(self, tid: str) -> int:
        """Sum halted vehicles across tid's incoming lanes."""
        assert self.conn is not None
        return int(
            sum(
                int(self.conn.lane.getLastStepHaltingNumber(lane_id))
                for lane_id in self._incoming_lanes[tid]
            )
        )

    @staticmethod
    def _build_yellow_state(green_state: str) -> str:
        """Convert active green signals ('G'/'g') in a phase state to yellow ('y')."""
        return "".join("y" if ch in ("G", "g") else ch for ch in green_state)

    def _advance_ticks(self, num_ticks: int) -> None:
        """Advance SUMO by num_ticks seconds and record network-wide KPIs."""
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

            total_q = sum(self._get_intersection_queue(tid) for tid in self.possible_agents)
            self._step_queue_lengths.append(total_q)

            arrived_ids = list(self.conn.simulation.getArrivedIDList())
            self._total_throughput += len(arrived_ids)
            for veh_id in arrived_ids:
                depart_step = self._vehicle_depart_steps.get(veh_id)
                if depart_step is not None:
                    self._completed_travel_times.append(float(current_tick - depart_step))

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        """Reset the multi-intersection SUMO simulation."""
        _ = options
        if self.use_gui or (not self.use_libsumo) or (not self._libsumo_active):
            self.close()

        sumo_seed = int(seed) if seed is not None else 42
        self.conn = self._open_sumo(seed=sumo_seed)

        self.agents = list(self.possible_agents)
        self.sim_step = 0
        self._total_throughput = 0
        self._vehicle_depart_steps = {}
        self._vehicle_waiting_times = {}
        self._completed_travel_times = []
        self._step_queue_lengths = []

        for tid in self.possible_agents:
            self._current_green_idx[tid] = 0
            self._phase_switches[tid] = 0
            first_phase_idx, _ = self._green_phases[tid][0]
            self.conn.trafficlight.setPhase(tid, first_phase_idx)
            self.conn.trafficlight.setPhaseDuration(tid, float(self.decision_interval + 100))

        obs = {tid: self._get_observation(tid) for tid in self.agents}
        infos = {tid: {} for tid in self.agents}
        return obs, infos

    def step(
        self, actions: dict[str, int]
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        """Execute one synchronized 5s decision interval across all intersections."""
        if self.conn is None:
            raise RuntimeError("Environment must be reset before calling step().")

        prev_wait = {tid: self._get_intersection_waiting_time(tid) for tid in self.agents}

        switching: dict[str, int] = {}
        for tid in self.agents:
            act = min(int(actions[tid]), len(self._green_phases[tid]) - 1)
            if act != self._current_green_idx[tid]:
                _, curr_state = self._green_phases[tid][self._current_green_idx[tid]]
                yellow_state = self._build_yellow_state(curr_state)
                self.conn.trafficlight.setRedYellowGreenState(tid, yellow_state)
                self.conn.trafficlight.setPhaseDuration(tid, float(self.yellow_duration + 10))
                self._phase_switches[tid] += 1
                switching[tid] = act
            else:
                self.conn.trafficlight.setPhaseDuration(tid, float(self.decision_interval + 100))

        if switching:
            self._advance_ticks(self.yellow_duration)
            for tid, target_act in switching.items():
                self._current_green_idx[tid] = target_act
                target_phase_idx, _ = self._green_phases[tid][target_act]
                self.conn.trafficlight.setProgram(tid, self._program_ids[tid])
                self.conn.trafficlight.setPhase(tid, target_phase_idx)
                self.conn.trafficlight.setPhaseDuration(
                    tid, float(self.decision_interval + 100)
                )
            self._advance_ticks(self.decision_interval - self.yellow_duration)
        else:
            self._advance_ticks(self.decision_interval)

        local_rewards: dict[str, float] = {}
        queues: dict[str, int] = {}
        for tid in self.agents:
            curr_w = self._get_intersection_waiting_time(tid)
            q = self._get_intersection_queue(tid)
            queues[tid] = q
            switched_flag = 1.0 if tid in switching else 0.0
            local_rewards[tid] = (
                (prev_wait[tid] - curr_w) / 100.0
                - 0.01 * q
                - self.switch_penalty * switched_flag
            )

        rewards: dict[str, float] = {}
        for tid in self.agents:
            nbs = self.neighbor_ids[tid]
            if nbs and self.coop_lambda > 0.0:
                nb_mean = sum(local_rewards[nb] for nb in nbs) / len(nbs)
                rewards[tid] = float(
                    (1.0 - self.coop_lambda) * local_rewards[tid] + self.coop_lambda * nb_mean
                )
            else:
                rewards[tid] = float(local_rewards[tid])

        truncated = self.sim_step >= self.max_steps
        obs = {tid: self._get_observation(tid) for tid in self.agents}
        terminations = {tid: False for tid in self.agents}
        truncations = {tid: truncated for tid in self.agents}
        infos = {
            tid: {
                "queue_length": queues[tid],
                "phase_switches": self._phase_switches[tid],
            }
            for tid in self.agents
        }

        if truncated:
            self.agents = []

        return obs, rewards, terminations, truncations, infos

    def get_episode_kpis(self) -> dict[str, float | int]:
        """Return network-wide episode KPIs (phase_switches is mean per intersection)."""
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
        mean_switches = (
            sum(self._phase_switches.values()) / len(self.possible_agents)
            if self.possible_agents
            else 0.0
        )
        return {
            "avg_waiting_time": round(avg_waiting_time, 4),
            "avg_queue_length": round(avg_queue_length, 4),
            "total_throughput": int(self._total_throughput),
            "avg_travel_time": round(avg_travel_time, 4),
            "phase_switches": round(mean_switches, 2),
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
