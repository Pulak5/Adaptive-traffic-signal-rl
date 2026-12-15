"""Real-world traffic video RL inference, counterfactual HUD, and SUMO export."""

from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from vision.lane_calibrator import LANE_ORDER, IntersectionCalibrator, _require_cv2

try:
    from ultralytics import YOLO  # type: ignore[import-not-found]
except ImportError as exc:  # pragma: no cover - guarded optional dependency
    YOLO = None  # type: ignore[assignment]
    _YOLO_IMPORT_ERROR = exc
else:
    _YOLO_IMPORT_ERROR = None


def _require_yolo() -> Any:
    """Return YOLO class or raise a helpful installation error."""
    if YOLO is None:
        raise ImportError(
            "ultralytics is required for real-world video inference. "
            "Install it with: pip install 'ultralytics>=8.1.0'"
        ) from _YOLO_IMPORT_ERROR
    return YOLO


class VideoTrafficRLTester:
    """Runs trained RL traffic signal policies on real intersection videos."""

    VEHICLE_CLASSES = [2, 3, 5, 7]  # COCO: car, motorcycle, bus, truck

    def __init__(
        self,
        agent_type: str = "dtse_ppo",
        calibrator: IntersectionCalibrator | None = None,
        yolo_weights: str = "yolov8n.pt",
        device: str = "cpu",
        decision_interval: float = 5.0,
        yellow_duration: float = 3.0,
        fixed_green_duration: float = 30.0,
        max_lane_capacity: int = 30,
        max_speed_mps: float = 13.89,
    ) -> None:
        """Initialize the video RL tester."""
        if agent_type not in ("ppo", "dtse_ppo", "dqn", "genders_dqn"):
            raise ValueError(f"Unsupported agent_type '{agent_type}'.")

        self.agent_type = agent_type
        self.calibrator = calibrator or IntersectionCalibrator()
        self.yolo_weights = yolo_weights
        self.device = device
        self.decision_interval = decision_interval
        self.yellow_duration = yellow_duration
        self.fixed_green_duration = fixed_green_duration
        self.max_lane_capacity = max_lane_capacity
        self.max_speed_mps = max_speed_mps

        self.num_lanes = len(LANE_ORDER)
        self.num_cells = 15
        self.cell_length = 5.0

        self.model, self.is_dtse, self.num_phases = self._load_policy(agent_type, device)
        yolo_cls = _require_yolo()
        self.detector = yolo_cls(yolo_weights)

    def _load_policy(self, agent_type: str, device: str) -> tuple[Any, bool, int]:
        """Load the trained RL checkpoint on CPU/GPU and infer phase count."""
        ckpt_dir = Path("results/checkpoints")
        if agent_type == "ppo":
            from stable_baselines3 import PPO

            ckpt = ckpt_dir / "ppo_single.zip"
            if not ckpt.exists():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
            model = PPO.load(str(ckpt), device=device)
            obs_dim = int(model.observation_space.shape[0])
            num_phases = max(2, obs_dim - 2 * self.num_lanes)
            return model, False, num_phases

        if agent_type == "dqn":
            from stable_baselines3 import DQN

            ckpt = ckpt_dir / "dqn_single.zip"
            if not ckpt.exists():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
            model = DQN.load(str(ckpt), device=device)
            obs_dim = int(model.observation_space.shape[0])
            num_phases = max(2, obs_dim - 2 * self.num_lanes)
            return model, False, num_phases

        if agent_type == "dtse_ppo":
            from agents.dtse_ppo import load_dtse_ppo

            ckpt = ckpt_dir / "dtse_ppo_single.zip"
            if not ckpt.exists():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
            model = load_dtse_ppo(ckpt)
            obs_dim = int(model.observation_space.shape[0])
            num_phases = max(
                2, obs_dim - 2 * self.num_lanes * self.num_cells - 2 * self.num_lanes
            )
            return model, True, num_phases

        from agents.genders_dqn import GendersDQTSCAAgent

        ckpt = ckpt_dir / "genders_dqn_single.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
        agent = GendersDQTSCAAgent.load(ckpt, device=device)
        return agent, True, agent.num_phases

    @staticmethod
    def _lanes_for_phase(phase_idx: int, num_phases: int) -> set[str]:
        """Map a discrete green phase index to active lane IDs."""
        if num_phases >= 4:
            mapping = {
                0: {"N_through", "S_through"},
                1: {"N_left", "S_left"},
                2: {"E_through", "W_through"},
                3: {"E_left", "W_left"},
            }
            return mapping.get(phase_idx % 4, {"N_through", "S_through"})
        return (
            {"N_left", "N_through", "S_left", "S_through"}
            if phase_idx % 2 == 0
            else {"E_left", "E_through", "W_left", "W_through"}
        )

    def _build_observation(
        self,
        presence: np.ndarray,
        speed_mat: np.ndarray,
        halted_counts: np.ndarray,
        total_counts: np.ndarray,
        active_phase: int,
    ) -> np.ndarray:
        """Build observation vector matching SingleIntersectionEnv or DTSESingleEnv."""
        halted_norm = np.clip(halted_counts / self.max_lane_capacity, 0.0, 1.0).astype(np.float32)
        density_norm = np.clip(total_counts / self.max_lane_capacity, 0.0, 1.0).astype(np.float32)
        phase_oh = np.zeros(self.num_phases, dtype=np.float32)
        phase_oh[active_phase % self.num_phases] = 1.0

        if self.is_dtse:
            obs = np.concatenate(
                [presence.ravel(), speed_mat.ravel(), halted_norm, density_norm, phase_oh]
            )
        else:
            obs = np.concatenate([halted_norm, density_norm, phase_oh])
        return np.clip(obs, 0.0, 1.0).astype(np.float32)

    def _predict_action(self, obs: np.ndarray) -> int:
        """Run deterministic policy inference."""
        if self.agent_type == "genders_dqn":
            return int(self.model.predict(obs, deterministic=True))
        act, _ = self.model.predict(obs, deterministic=True)
        return int(act)

    @staticmethod
    def export_sumo_routes(
        arrivals: list[tuple[float, str, str]],
        output_rou: Path,
        net_path: Path = Path("nets/1x1/single.net.xml"),
    ) -> Path:
        """Export recorded video vehicle arrivals to a closed-loop SUMO .rou.xml."""
        sumo_home = os.environ.get("SUMO_HOME", "/usr/share/sumo")
        tools_dir = os.path.join(sumo_home, "tools")
        if tools_dir not in sys.path:
            sys.path.append(tools_dir)

        edge_pairs_by_movement: dict[tuple[str, str], tuple[str, str]] = {}
        if net_path.exists():
            import sumolib  # type: ignore[import-not-found]

            net = sumolib.net.readNet(str(net_path))
            center = net.getNode("B1")
            cx, cy = center.getCoord()
            for in_edge in center.getIncoming():
                if in_edge.isSpecial():
                    continue
                fx, fy = in_edge.getFromNode().getCoord()
                dx, dy = fx - cx, fy - cy
                if abs(dy) >= abs(dx):
                    app = "N" if dy > 0 else "S"
                else:
                    app = "E" if dx > 0 else "W"
                for out_edge, conns in in_edge.getOutgoing().items():
                    if out_edge.isSpecial():
                        continue
                    dirs = {c.getDirection() for c in conns}
                    if "s" in dirs:
                        edge_pairs_by_movement[(app, "through")] = (
                            in_edge.getID(),
                            out_edge.getID(),
                        )
                    elif dirs & {"l", "L"}:
                        edge_pairs_by_movement[(app, "left")] = (
                            in_edge.getID(),
                            out_edge.getID(),
                        )

        root = ET.Element(
            "routes",
            attrib={
                "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
                "xsi:noNamespaceSchemaLocation": "http://sumo.dlr.de/xsd/routes_file.xsd",
            },
        )
        arrivals_sorted = sorted(arrivals, key=lambda x: x[0])
        for idx, (depart, app, movement) in enumerate(arrivals_sorted):
            pair = edge_pairs_by_movement.get((app, movement))
            if pair is None:
                continue
            veh_el = ET.SubElement(
                root,
                "vehicle",
                attrib={
                    "id": f"vid_{idx}",
                    "depart": f"{depart:.2f}",
                    "departLane": "best",
                    "departSpeed": "max",
                },
            )
            ET.SubElement(veh_el, "route", attrib={"edges": f"{pair[0]} {pair[1]}"})

        tree = ET.ElementTree(root)
        ET.indent(tree, space="    ")
        output_rou.parent.mkdir(parents=True, exist_ok=True)
        tree.write(output_rou, encoding="utf-8", xml_declaration=True)
        return output_rou

    def run(
        self,
        video_path: str | Path,
        output_video: str | Path = "results/videos/rl_annotated_output.mp4",
        export_rou: str | Path | None = "nets/1x1/real_video.rou.xml",
    ) -> dict[str, Any]:
        """Run YOLO + ByteTrack + RL policy on a video and render annotated output."""
        cv2_mod = _require_cv2()
        vid_path = Path(video_path)
        if not vid_path.exists():
            raise FileNotFoundError(f"Input video not found: {vid_path}")

        cap = cv2_mod.VideoCapture(str(vid_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {vid_path}")

        fps = float(cap.get(cv2_mod.CAP_PROP_FPS) or 30.0)
        width = int(cap.get(cv2_mod.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2_mod.CAP_PROP_FRAME_HEIGHT))
        dt = 1.0 / max(1.0, fps)

        out_vid_path = Path(output_video)
        out_vid_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2_mod.VideoWriter(
            str(out_vid_path),
            cv2_mod.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

        # Tracking & virtual controller state
        prev_dist: dict[int, float] = {}
        ema_speed: dict[int, float] = {}
        seen_tracks: set[int] = set()
        recorded_arrivals: list[tuple[float, str, str]] = []
        approach_wait_sec = {"N": 0.0, "E": 0.0, "S": 0.0, "W": 0.0}

        rl_phase = 0
        rl_yellow_timer = 0.0
        rl_pending_phase: int | None = None
        rl_decision_timer = self.decision_interval
        phase_switches = 0

        rl_green_queue_served = 0
        fixed_green_queue_served = 0
        rl_starvation_events = 0
        frame_idx = 0

        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                sim_time = frame_idx * dt
                results = self.detector.track(
                    frame,
                    persist=True,
                    classes=self.VEHICLE_CLASSES,
                    verbose=False,
                )

                presence = np.zeros((self.num_lanes, self.num_cells), dtype=np.float32)
                speed_mat = np.zeros((self.num_lanes, self.num_cells), dtype=np.float32)
                halted_counts = np.zeros(self.num_lanes, dtype=np.float32)
                total_counts = np.zeros(self.num_lanes, dtype=np.float32)
                lane_to_idx = {lid: i for i, lid in enumerate(LANE_ORDER)}

                boxes_to_draw: list[tuple[int, int, int, int, int, float, bool]] = []

                if results and results[0].boxes is not None and results[0].boxes.id is not None:
                    xyxy = results[0].boxes.xyxy.cpu().numpy()
                    ids = results[0].boxes.id.int().cpu().tolist()

                    for box, tid in zip(xyxy, ids):
                        x1, y1, x2, y2 = [int(v) for v in box]
                        bc_x, bc_y = (x1 + x2) / 2.0, float(y2)
                        mapped = self.calibrator.map_point(bc_x, bc_y, width, height)

                        spd = ema_speed.get(tid, 0.0)
                        if mapped is not None:
                            lane_id, dist_m = mapped
                            if tid in prev_dist:
                                inst_spd = abs(prev_dist[tid] - dist_m) / dt
                                spd = 0.3 * min(25.0, inst_spd) + 0.7 * spd
                            prev_dist[tid] = dist_m
                            ema_speed[tid] = spd

                            if tid not in seen_tracks:
                                seen_tracks.add(tid)
                                app, mv = lane_id.split("_", maxsplit=1)
                                recorded_arrivals.append((sim_time, app, mv))

                            l_idx = lane_to_idx[lane_id]
                            total_counts[l_idx] += 1.0
                            is_halted = spd < 0.8
                            if is_halted:
                                halted_counts[l_idx] += 1.0

                            cell_idx = min(
                                self.num_cells - 1,
                                max(0, int(dist_m / self.cell_length)),
                            )
                            presence[l_idx, cell_idx] = 1.0
                            speed_mat[l_idx, cell_idx] = min(1.0, spd / self.max_speed_mps)
                            boxes_to_draw.append((x1, y1, x2, y2, tid, spd, is_halted))
                        else:
                            boxes_to_draw.append((x1, y1, x2, y2, tid, spd, False))

                # Update virtual RL signal controller
                if rl_yellow_timer > 0.0:
                    rl_yellow_timer = max(0.0, rl_yellow_timer - dt)
                    if rl_yellow_timer == 0.0 and rl_pending_phase is not None:
                        rl_phase = rl_pending_phase
                        rl_pending_phase = None
                        rl_decision_timer = 0.0
                else:
                    rl_decision_timer += dt
                    if rl_decision_timer >= self.decision_interval:
                        rl_decision_timer = 0.0
                        obs = self._build_observation(
                            presence, speed_mat, halted_counts, total_counts, rl_phase
                        )
                        target = self._predict_action(obs)
                        if target != rl_phase:
                            rl_pending_phase = target
                            rl_yellow_timer = self.yellow_duration
                            phase_switches += 1

                # Counterfactual Fixed-Time phase (30s cyclic)
                fixed_phase = int(sim_time // self.fixed_green_duration) % self.num_phases

                # Accumulate 1Hz counterfactual metrics
                if frame_idx % max(1, int(round(fps))) == 0:
                    rl_green_lanes = self._lanes_for_phase(rl_phase, self.num_phases)
                    fx_green_lanes = self._lanes_for_phase(fixed_phase, self.num_phases)
                    for i, lid in enumerate(LANE_ORDER):
                        if lid in rl_green_lanes:
                            rl_green_queue_served += int(halted_counts[i])
                        if lid in fx_green_lanes:
                            fixed_green_queue_served += int(halted_counts[i])

                    for app in ("N", "E", "S", "W"):
                        app_q = sum(
                            halted_counts[lane_to_idx[f"{app}_{m}"]]
                            for m in ("left", "through")
                        )
                        app_green = any(f"{app}_{m}" in rl_green_lanes for m in ("left", "through"))
                        if app_q > 0 and not app_green:
                            approach_wait_sec[app] += 1.0
                            if approach_wait_sec[app] > 45.0:
                                rl_starvation_events += 1
                        else:
                            approach_wait_sec[app] = 0.0

                # Render DTSE 15-cell overlays
                overlay = frame.copy()
                for l_idx, lid in enumerate(LANE_ORDER):
                    for c in range(self.num_cells):
                        if presence[l_idx, c] > 0.5:
                            poly = self.calibrator.cell_polygon_pixels(
                                lid, c, self.cell_length, width, height
                            )
                            color = (0, 140, 255) if speed_mat[l_idx, c] < 0.1 else (0, 220, 120)
                            cv2_mod.fillPoly(overlay, [poly], color)
                cv2_mod.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)

                # Render vehicle boxes
                for x1, y1, x2, y2, tid, spd, is_halted in boxes_to_draw:
                    color = (0, 120, 255) if is_halted else (40, 220, 120)
                    cv2_mod.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2_mod.putText(
                        frame,
                        f"#{tid} {spd * 3.6:.0f}km/h",
                        (x1, max(18, y1 - 6)),
                        cv2_mod.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        color,
                        1,
                    )

                # Render Top Telemetry HUD
                cv2_mod.rectangle(frame, (0, 0), (width, 46), (10, 15, 28), -1)
                state_str = "YELLOW" if rl_yellow_timer > 0.0 else f"GREEN P{rl_phase}"
                hud_txt = (
                    f"Agent: {self.agent_type.upper()} ({state_str}) | Fixed: P{fixed_phase} | "
                    f"RL Queue Served: {rl_green_queue_served} vs Fixed: {fixed_green_queue_served} | "
                    f"Switches: {phase_switches} | Starvation: {rl_starvation_events}"
                )
                cv2_mod.putText(
                    frame,
                    hud_txt,
                    (14, 30),
                    cv2_mod.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (230, 245, 255),
                    2,
                )

                writer.write(frame)
                frame_idx += 1
        finally:
            cap.release()
            writer.release()

        if export_rou is not None:
            self.export_sumo_routes(recorded_arrivals, Path(export_rou))

        return {
            "frames_processed": frame_idx,
            "vehicles_tracked": len(seen_tracks),
            "rl_green_queue_served": rl_green_queue_served,
            "fixed_green_queue_served": fixed_green_queue_served,
            "rl_starvation_events": rl_starvation_events,
            "phase_switches": phase_switches,
            "output_video": str(out_vid_path),
            "exported_rou": str(export_rou) if export_rou else None,
        }
