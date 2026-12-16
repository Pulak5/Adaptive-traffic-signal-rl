"""Flask web application for live SUMO traffic signal visualization & benchmarks."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.sim_streamer import LiveSumoSimulator

app = Flask(__name__, template_folder="templates", static_folder="static")

simulator = LiveSumoSimulator(project_root=PROJECT_ROOT)
HAS_LIBSUMO = importlib.util.find_spec("libsumo") is not None
_STATE_LOCK = threading.Lock()
_ACTIVE_STOP_EVENT = threading.Event()


def _load_benchmarks() -> dict[str, list[dict[str, Any]]]:
    """Load available benchmark CSV tables from results/logs/."""
    logs_dir = PROJECT_ROOT / "results" / "logs"
    mapping = {
        "1x1": logs_dir / "single_intersection_benchmark.csv",
        "2x2": logs_dir / "multi_intersection_2x2_benchmark.csv",
        "4x4": logs_dir / "multi_intersection_4x4_benchmark.csv",
        "paper": logs_dir / "paper_comparison_benchmark.csv",
    }
    out: dict[str, list[dict[str, Any]]] = {}
    for grid, csv_path in mapping.items():
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            out[grid] = df.to_dict(orient="records")
        else:
            out[grid] = []
    return out


@app.get("/")
def index() -> str:
    """Render the main live simulation & benchmark dashboard."""
    return render_template("index.html")


@app.get("/api/meta")
def api_meta() -> Response:
    """Return available grids, scenarios, trained checkpoints, and benchmarks."""
    grids = [g for g in ("1x1", "2x2", "4x4") if (PROJECT_ROOT / "nets" / g).exists()]
    scenarios_by_grid = {
        "1x1": ["uniform", "rush_hour", "bursty", "weibull_burr"],
        "2x2": ["uniform", "rush_hour"],
        "4x4": ["uniform", "rush_hour"],
    }
    agents_by_grid = {
        "1x1": [
            "Fixed-Time",
            "Max-Pressure",
            "Tabular Q",
            "DQN",
            "PPO",
            "Genders-2016 (DTSE-2D-CNN-DQN)",
            "Ours Improved (DTSE-1D-CNN-PPO)",
        ],
        "2x2": ["Fixed-Time", "Max-Pressure", "IPPO", "MAPPO"],
        "4x4": ["Fixed-Time", "Max-Pressure", "IPPO", "MAPPO"],
    }
    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints"
    checkpoints = (
        sorted(p.name for p in ckpt_dir.iterdir() if p.suffix in (".zip", ".pt", ".npz"))
        if ckpt_dir.exists()
        else []
    )
    return jsonify(
        {
            "grids": grids,
            "scenarios": scenarios_by_grid,
            "agents": agents_by_grid,
            "checkpoints": checkpoints,
            "benchmarks": _load_benchmarks(),
            "sumo_backend": "libsumo" if HAS_LIBSUMO else "traci",
        }
    )


@app.get("/api/geometry/<grid>")
def api_geometry(grid: str) -> Response | tuple[Response, int]:
    """Return static SUMO road, lane, junction, and signal head geometry."""
    try:
        geom = simulator.get_network_geometry(grid)
        return jsonify(geom)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/api/stream")
def api_stream() -> Response:
    """Stream live 1-second SUMO frames over Server-Sent Events (SSE)."""
    grid = request.args.get("grid", "1x1")
    scenario = request.args.get("scenario", "uniform")
    agent = request.args.get("agent", "Fixed-Time")
    max_steps = min(3600, max(60, int(request.args.get("max_steps", 600))))
    speed = max(1, min(20, int(request.args.get("speed", 2))))

    # Map playback speed multiplier (1x, 2x, 5x, 10x) to per-tick delay
    delay_ms_map = {1: 200, 2: 100, 5: 40, 10: 10}
    step_delay_ms = delay_ms_map.get(speed, max(5, int(200 / speed)))

    with _STATE_LOCK:
        global _ACTIVE_STOP_EVENT
        _ACTIVE_STOP_EVENT.set()
        stop_event = threading.Event()
        _ACTIVE_STOP_EVENT = stop_event

    def event_stream() -> Any:
        try:
            for frame in simulator.stream_episode(
                grid=grid,
                scenario=scenario,
                agent_name=agent,
                max_steps=max_steps,
                step_delay_ms=step_delay_ms,
                stop_event=stop_event,
            ):
                if stop_event.is_set():
                    break
                yield f"data: {json.dumps(frame)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'error': str(exc), 'done': True})}\n\n"

    headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
    return Response(event_stream(), mimetype="text/event-stream", headers=headers)


@app.post("/api/stop")
def api_stop() -> Response:
    """Stop the currently active SUMO simulation stream."""
    with _STATE_LOCK:
        _ACTIVE_STOP_EVENT.set()
    return jsonify({"status": "stopped"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, threaded=True, debug=False)
