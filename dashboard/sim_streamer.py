"""Live SUMO simulation streamer and network geometry extractor for Flask UI."""

from __future__ import annotations

import itertools
import math
import os
import sys
import threading
from collections.abc import Generator
from pathlib import Path
from typing import Any
import uuid

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure SUMO_HOME/tools is importable for sumolib without shadowing site-packages libsumo
_sumo_home = os.environ.get("SUMO_HOME", "/usr/share/sumo")
_sumo_tools = os.path.join(_sumo_home, "tools")
if _sumo_tools not in sys.path:
    sys.path.append(_sumo_tools)

import sumolib  # type: ignore[import-not-found]

try:
    import traci  # type: ignore[import-not-found]
    import traci.main  # type: ignore[import-not-found]
except ImportError:
    traci = None

from agents.fixed_time import FixedTimeController
from agents.max_pressure import MaxPressureController
from agents.multi_baselines import MultiFixedTimePolicy, MultiMaxPressurePolicy
from evaluation.metrics import TrafficMetricsTracker

_SUMO_LOCK = threading.Lock()
_STREAM_LABEL_COUNTER = itertools.count(1)


class LiveSumoSimulator:
    """Streams 1-second SUMO simulation frames and extracts network geometry."""

    def __init__(self, project_root: Path = PROJECT_ROOT) -> None:
        self.project_root = project_root
        self.ckpt_dir = project_root / "results" / "checkpoints"

    def resolve_paths(self, grid: str, scenario: str) -> tuple[Path, Path]:
        """Resolve .sumocfg and .rou.xml paths for a grid and scenario."""
        if grid == "1x1":
            sumocfg = self.project_root / "nets" / "1x1" / "single.sumocfg"
            route_file = self.project_root / "nets" / "1x1" / f"{scenario}.rou.xml"
            net_file = self.project_root / "nets" / "1x1" / "single.net.xml"
        elif grid in ("2x2", "4x4"):
            sumocfg = self.project_root / "nets" / grid / f"grid_{grid}.sumocfg"
            route_file = self.project_root / "nets" / grid / f"{scenario}_{grid}.rou.xml"
            if not route_file.exists():
                for fallback_sc in ("rush_hour", "uniform"):
                    candidate = (
                        self.project_root / "nets" / grid / f"{fallback_sc}_{grid}.rou.xml"
                    )
                    if candidate.exists():
                        route_file = candidate
                        break
            net_file = self.project_root / "nets" / grid / f"grid_{grid}.net.xml"
        else:
            raise ValueError(f"Unsupported grid '{grid}'.")

        if not net_file.exists():
            raise FileNotFoundError(f"Network file not found: {net_file}")
        if not sumocfg.exists():
            raise FileNotFoundError(f"SUMO config not found: {sumocfg}")
        if not route_file.exists():
            raise FileNotFoundError(f"Route file not found: {route_file}")
        return sumocfg, route_file

    def get_network_geometry(self, grid: str) -> dict[str, Any]:
        """Extract bounds, lane shapes, junctions, and TLS stop-line signal heads."""
        if grid == "1x1":
            net_path = self.project_root / "nets" / "1x1" / "single.net.xml"
        elif grid in ("2x2", "4x4"):
            net_path = self.project_root / "nets" / grid / f"grid_{grid}.net.xml"
        else:
            raise ValueError(f"Unsupported grid '{grid}'.")

        if not net_path.exists():
            raise FileNotFoundError(f"Network file not found: {net_path}")

        net = sumolib.net.readNet(str(net_path))
        bbox = net.getBBoxXY()
        bounds = [
            round(float(bbox[0][0]), 2),
            round(float(bbox[0][1]), 2),
            round(float(bbox[1][0]), 2),
            round(float(bbox[1][1]), 2),
        ]

        lanes: list[dict[str, Any]] = []
        for edge in net.getEdges():
            if edge.isSpecial():
                continue
            for lane in edge.getLanes():
                shape = [[round(float(x), 2), round(float(y), 2)] for x, y in lane.getShape()]
                lanes.append(
                    {
                        "id": lane.getID(),
                        "shape": shape,
                        "width": round(float(lane.getWidth()), 2),
                    }
                )

        tls_ids = {tls.getID() for tls in net.getTrafficLights()}
        junctions: list[dict[str, Any]] = []
        for node in net.getNodes():
            if node.getType() == "internal":
                continue
            jx, jy = node.getCoord()
            jid = node.getID()
            junctions.append(
                {
                    "id": jid,
                    "x": round(float(jx), 2),
                    "y": round(float(jy), 2),
                    "is_tls": jid in tls_ids,
                }
            )

        tls_signals: dict[str, list[dict[str, Any]]] = {}
        for tls in net.getTrafficLights():
            tid = tls.getID()
            seen_indices: set[int] = set()
            heads: list[dict[str, Any]] = []
            for conn_obj in tls.getConnections():
                link_idx = int(conn_obj[2])
                if link_idx in seen_indices or link_idx < 0:
                    continue
                seen_indices.add(link_idx)
                in_lane = conn_obj[0]
                shape = in_lane.getShape()
                if len(shape) >= 2:
                    x1, y1 = shape[-2]
                    x2, y2 = shape[-1]
                    angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
                else:
                    x2, y2 = shape[0]
                    angle = 0.0
                heads.append(
                    {
                        "link_idx": link_idx,
                        "x": round(float(x2), 2),
                        "y": round(float(y2), 2),
                        "angle": round(float(angle), 1),
                    }
                )
            heads.sort(key=lambda h: h["link_idx"])
            tls_signals[tid] = heads

        return {
            "grid": grid,
            "bounds": bounds,
            "lanes": lanes,
            "junctions": junctions,
            "tls_signals": tls_signals,
        }

    @staticmethod
    def _purge_stale_traci() -> None:
        """Close and remove any leftover TraCI connections across traci/traci.main."""
        if traci is None:
            return
        traci_main = getattr(traci, "main", None)
        mods = (traci, traci_main) if traci_main is not None else (traci,)
        for mod in mods:
            conns = getattr(mod, "_connections", None)
            if isinstance(conns, dict):
                for lbl in list(conns.keys()):
                    try:
                        traci.switch(lbl)
                        traci.close()
                    except Exception:
                        pass
                    conns.pop(lbl, None)

    @staticmethod
    def _open_sumo(sumocfg: Path, route_file: Path, use_libsumo: bool, label: str) -> Any:
        """Start headless SUMO via lazy-imported libsumo with traci fallback."""
        sumo_args = [
            "-c",
            str(sumocfg),
            "-r",
            str(route_file),
            "--no-step-log",
            "true",
            "--no-warnings",
            "true",
            "--seed",
            "42",
        ]
        if use_libsumo:
            sumo_tools_paths = [p for p in sys.path if p.rstrip("/").endswith("sumo/tools")]
            if sumo_tools_paths:
                sys.path = [p for p in sys.path if p not in sumo_tools_paths] + sumo_tools_paths
            try:
                import libsumo  # type: ignore[import-not-found]

                libsumo.start(["sumo", *sumo_args])
                return libsumo
            except Exception:
                pass

        if traci is None:
            raise ImportError("traci could not be imported.")

        conns = getattr(traci, "_connections", {})
        if label in conns:
            try:
                traci.switch(label)
                traci.close()
            except Exception:
                pass
            conns.pop(label, None)
        traci.start(["sumo", *sumo_args], label=label)
        return traci.getConnection(label)

    @staticmethod
    def _collect_frame(
        sim_step: int,
        conn: Any,
        tls_ids: list[str],
        tracker: TrafficMetricsTracker,
        done: bool,
    ) -> dict[str, Any]:
        """Build a JSON-serializable frame dictionary for the current tick."""
        vehicles: list[dict[str, Any]] = []
        for vid in conn.vehicle.getIDList():
            x, y = conn.vehicle.getPosition(vid)
            angle = float(conn.vehicle.getAngle(vid))
            speed = float(conn.vehicle.getSpeed(vid))
            vehicles.append(
                {
                    "id": vid,
                    "x": round(float(x), 1),
                    "y": round(float(y), 1),
                    "angle": round(angle, 1),
                    "halted": speed < 0.1,
                }
            )

        signals = {
            tid: str(conn.trafficlight.getRedYellowGreenState(tid))
            for tid in tls_ids
        }
        kpis = tracker.to_dict()
        num_tls = max(1, len(tls_ids))
        switches = (
            int(kpis["phase_switches"])
            if num_tls == 1
            else round(float(kpis["phase_switches"]) / num_tls, 1)
        )
        return {
            "step": sim_step,
            "vehicles": vehicles,
            "signals": signals,
            "metrics": {
                "avg_waiting_time": round(float(kpis["avg_waiting_time"]), 2),
                "avg_queue_length": round(float(kpis["avg_queue_length"]), 2),
                "total_throughput": int(kpis["total_throughput"]),
                "phase_switches": switches,
            },
            "done": done,
        }

    def _load_agent(self, grid: str, agent_name: str) -> tuple[Any, bool]:
        """Load the requested controller and return (controller, use_libsumo)."""
        if agent_name in ("Fixed-Time", "Max-Pressure"):
            if grid == "1x1":
                ctrl = (
                    FixedTimeController(green_duration=30, yellow_duration=3)
                    if agent_name == "Fixed-Time"
                    else MaxPressureController(decision_interval=5, yellow_duration=3)
                )
                return ctrl, True
            ctrl = (
                MultiFixedTimePolicy(green_duration=30, decision_interval=5)
                if agent_name == "Fixed-Time"
                else MultiMaxPressurePolicy()
            )
            return ctrl, True

        if grid == "1x1":
            if agent_name == "Tabular Q":
                from agents.tabular_q import TabularQAgent

                ckpt = self.ckpt_dir / "tabular_q_single.npz"
                if not ckpt.exists():
                    raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
                return TabularQAgent.load(ckpt), True
            if agent_name == "DQN":
                from stable_baselines3 import DQN

                ckpt = self.ckpt_dir / "dqn_single.zip"
                if not ckpt.exists():
                    raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
                return DQN.load(str(ckpt), device="cpu"), False
            if agent_name == "PPO":
                from stable_baselines3 import PPO

                ckpt = self.ckpt_dir / "ppo_single.zip"
                if not ckpt.exists():
                    raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
                return PPO.load(str(ckpt), device="cpu"), False
            if agent_name == "Genders-2016 (DTSE-2D-CNN-DQN)":
                from agents.genders_dqn import GendersDQTSCAAgent

                ckpt = self.ckpt_dir / "genders_dqn_single.pt"
                if not ckpt.exists():
                    raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
                return GendersDQTSCAAgent.load(ckpt, device="cpu"), True
            if agent_name == "Ours Improved (DTSE-1D-CNN-PPO)":
                from agents.dtse_ppo import load_dtse_ppo

                ckpt = self.ckpt_dir / "dtse_ppo_single.zip"
                if not ckpt.exists():
                    raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
                return load_dtse_ppo(ckpt), False
            raise ValueError(f"Agent '{agent_name}' is not supported on grid '1x1'.")

        if agent_name in ("IPPO", "MAPPO"):
            from agents.marl_agent import MARLController

            ckpt = self.ckpt_dir / f"{agent_name.lower()}_{grid}.pt"
            if not ckpt.exists():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
            return MARLController.load(ckpt, device="cpu"), True

        raise ValueError(f"Agent '{agent_name}' is not supported on grid '{grid}'.")

    def stream_episode(
        self,
        grid: str,
        scenario: str,
        agent_name: str,
        max_steps: int = 600,
        step_delay_ms: int = 100,
        stop_event: threading.Event | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        """Stream 1-second simulation frames for any grid and controller."""
        sumocfg, route_file = self.resolve_paths(grid, scenario)
        controller, _ = self._load_agent(grid, agent_name)
        use_libsumo = False
        cancel = stop_event or threading.Event()

        with _SUMO_LOCK:
            self._purge_stale_traci()
            try:
                if grid == "1x1" and agent_name in ("Fixed-Time", "Max-Pressure"):
                    yield from self._stream_1x1_baseline(
                        sumocfg, route_file, controller, use_libsumo, max_steps, step_delay_ms, cancel
                    )
                elif grid == "1x1":
                    yield from self._stream_1x1_rl(
                        sumocfg, route_file, agent_name, controller, use_libsumo, max_steps, step_delay_ms, cancel
                    )
                else:
                    yield from self._stream_multi(
                        sumocfg, route_file, agent_name, controller, use_libsumo, max_steps, step_delay_ms, cancel
                    )
            finally:
                self._purge_stale_traci()

    def _stream_1x1_baseline(
        self,
        sumocfg: Path,
        route_file: Path,
        controller: Any,
        use_libsumo: bool,
        max_steps: int,
        step_delay_ms: int,
        stop_event: threading.Event,
    ) -> Generator[dict[str, Any], None, None]:
        """Stream 1x1 Fixed-Time or Max-Pressure tick by tick."""
        tracker = TrafficMetricsTracker()
        label = f"live_1x1_{next(_STREAM_LABEL_COUNTER)}_{uuid.uuid4().hex[:6]}"
        conn = self._open_sumo(sumocfg, route_file, use_libsumo, label)
        try:
            tls_ids = sorted(list(conn.trafficlight.getIDList()))
            for sim_step in range(max_steps):
                if stop_event.is_set():
                    break
                if sim_step > 0 and conn.simulation.getMinExpectedNumber() <= 0:
                    break
                switched = controller.step(sim_step, conn)
                conn.simulationStep()
                tracker.record_step(sim_step, conn, phase_switched=switched)
                done = (sim_step == max_steps - 1) or (conn.simulation.getMinExpectedNumber() <= 0)
                yield self._collect_frame(sim_step + 1, conn, tls_ids, tracker, done=done)
                if done or stop_event.wait(step_delay_ms / 1000.0):
                    break
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _stream_1x1_rl(
        self,
        sumocfg: Path,
        route_file: Path,
        agent_name: str,
        model: Any,
        use_libsumo: bool,
        max_steps: int,
        step_delay_ms: int,
        stop_event: threading.Event,
    ) -> Generator[dict[str, Any], None, None]:
        """Stream 1x1 RL agent tick by tick with 5s decisions & 3s yellow."""
        is_dtse = agent_name in (
            "Genders-2016 (DTSE-2D-CNN-DQN)",
            "Ours Improved (DTSE-1D-CNN-PPO)",
        )
        if is_dtse:
            from envs.sumo_dtse_env import DTSESingleIntersectionEnv

            env: Any = DTSESingleIntersectionEnv(
                sumocfg_path=str(sumocfg),
                route_file=str(route_file),
                max_steps=max_steps,
                reward_mode="paper_delay" if agent_name.startswith("Genders") else "fair_hybrid",
                use_gui=False,
                use_libsumo=use_libsumo,
            )
        else:
            from envs.sumo_single_env import SingleIntersectionEnv

            env = SingleIntersectionEnv(
                sumocfg_path=str(sumocfg),
                route_file=str(route_file),
                max_steps=max_steps,
                use_gui=False,
                use_libsumo=use_libsumo,
            )
        tracker = TrafficMetricsTracker()
        try:
            obs, _ = env.reset(seed=42)
            conn = env.conn
            assert conn is not None and env.tls_id is not None
            tls_ids = [env.tls_id]
            decision_interval = env.decision_interval
            yellow_duration = env.yellow_duration

            yellow_remaining = 0
            pending_action: int | None = None
            steps_since_decision = decision_interval  # Decide immediately at step 0

            for sim_step in range(max_steps):
                if stop_event.is_set():
                    break
                if sim_step > 0 and conn.simulation.getMinExpectedNumber() <= 0:
                    break

                phase_switched = False
                if yellow_remaining > 0:
                    yellow_remaining -= 1
                    if yellow_remaining == 0 and pending_action is not None:
                        env.current_green_phase_idx = pending_action
                        target_idx, _ = env._green_phases[pending_action]
                        conn.trafficlight.setProgram(env.tls_id, env._program_id)
                        conn.trafficlight.setPhase(env.tls_id, target_idx)
                        conn.trafficlight.setPhaseDuration(env.tls_id, float(decision_interval + 100))
                        pending_action = None
                        steps_since_decision = 0
                else:
                    if steps_since_decision >= decision_interval:
                        obs = env._get_observation()
                        if agent_name in ("Tabular Q", "Genders-2016 (DTSE-2D-CNN-DQN)"):
                            act = int(model.predict(obs, deterministic=True))
                        else:
                            raw_act, _ = model.predict(obs, deterministic=True)
                            act = int(raw_act)
                        steps_since_decision = 0
                        if act != env.current_green_phase_idx:
                            _, curr_state = env._green_phases[env.current_green_phase_idx]
                            yellow_state = env._build_yellow_state(curr_state)
                            conn.trafficlight.setRedYellowGreenState(env.tls_id, yellow_state)
                            conn.trafficlight.setPhaseDuration(env.tls_id, float(yellow_duration + 10))
                            pending_action = act
                            yellow_remaining = yellow_duration
                            phase_switched = True
                        else:
                            conn.trafficlight.setPhaseDuration(
                                env.tls_id, float(decision_interval + 100)
                            )
                    steps_since_decision += 1

                conn.simulationStep()
                tracker.record_step(sim_step, conn, phase_switched=phase_switched)
                done = (sim_step == max_steps - 1) or (conn.simulation.getMinExpectedNumber() <= 0)
                yield self._collect_frame(sim_step + 1, conn, tls_ids, tracker, done=done)
                if done or stop_event.wait(step_delay_ms / 1000.0):
                    break
        finally:
            env.close()

    def _stream_multi(
        self,
        sumocfg: Path,
        route_file: Path,
        agent_name: str,
        policy: Any,
        use_libsumo: bool,
        max_steps: int,
        step_delay_ms: int,
        stop_event: threading.Event,
    ) -> Generator[dict[str, Any], None, None]:
        """Stream 2x2 or 4x4 Fixed-Time, Max-Pressure, IPPO, or MAPPO tick by tick."""
        from envs.sumo_multi_env import MultiIntersectionEnv

        env = MultiIntersectionEnv(
            sumocfg_path=str(sumocfg),
            route_file=str(route_file),
            max_steps=max_steps,
            use_gui=False,
            use_libsumo=use_libsumo,
        )
        tracker = TrafficMetricsTracker()
        try:
            env.reset(seed=42)
            if hasattr(policy, "reset"):
                policy.reset()
            conn = env.conn
            assert conn is not None
            tls_ids = list(env.possible_agents)
            decision_interval = env.decision_interval
            yellow_duration = env.yellow_duration

            yellow_remaining = 0
            pending_switches: dict[str, int] = {}
            steps_since_decision = decision_interval

            for sim_step in range(max_steps):
                if stop_event.is_set():
                    break
                if sim_step > 0 and conn.simulation.getMinExpectedNumber() <= 0:
                    break

                switch_count_this_step = 0
                if yellow_remaining > 0:
                    yellow_remaining -= 1
                    if yellow_remaining == 0 and pending_switches:
                        for tid, target_act in pending_switches.items():
                            env._current_green_idx[tid] = target_act
                            target_phase_idx, _ = env._green_phases[tid][target_act]
                            conn.trafficlight.setProgram(tid, env._program_ids[tid])
                            conn.trafficlight.setPhase(tid, target_phase_idx)
                            conn.trafficlight.setPhaseDuration(
                                tid, float(decision_interval + 100)
                            )
                        pending_switches.clear()
                        steps_since_decision = 0
                else:
                    if steps_since_decision >= decision_interval:
                        if agent_name in ("IPPO", "MAPPO"):
                            obs_dict = {tid: env._get_observation(tid) for tid in tls_ids}
                            actions = policy.predict(
                                obs_dict, agent_order=tls_ids, deterministic=True
                            )
                        else:
                            actions = policy.predict(env)
                        steps_since_decision = 0

                        for tid in tls_ids:
                            act = min(int(actions[tid]), len(env._green_phases[tid]) - 1)
                            if act != env._current_green_idx[tid]:
                                _, curr_state = env._green_phases[tid][env._current_green_idx[tid]]
                                yellow_state = env._build_yellow_state(curr_state)
                                conn.trafficlight.setRedYellowGreenState(tid, yellow_state)
                                conn.trafficlight.setPhaseDuration(
                                    tid, float(yellow_duration + 10)
                                )
                                pending_switches[tid] = act
                                switch_count_this_step += 1
                            else:
                                conn.trafficlight.setPhaseDuration(
                                    tid, float(decision_interval + 100)
                                )

                        if pending_switches:
                            yellow_remaining = yellow_duration
                    steps_since_decision += 1

                conn.simulationStep()
                tracker.record_step(sim_step, conn, phase_switched=False)
                if switch_count_this_step > 0:
                    tracker._phase_switches += switch_count_this_step

                done = (sim_step == max_steps - 1) or (conn.simulation.getMinExpectedNumber() <= 0)
                yield self._collect_frame(sim_step + 1, conn, tls_ids, tracker, done=done)
                if done or stop_event.wait(step_delay_ms / 1000.0):
                    break
        finally:
            env.close()
