"""Flask web application for live SUMO traffic signal visualization & benchmarks."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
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

try:
    import traci  # type: ignore[import-not-found]
    import traci.main  # type: ignore[import-not-found]
except ImportError:
    traci = None

app = Flask(__name__, template_folder="templates", static_folder="static")

simulator = LiveSumoSimulator(project_root=PROJECT_ROOT)
HAS_LIBSUMO = importlib.util.find_spec("libsumo") is not None
_STATE_LOCK = threading.Lock()
_ASSET_LOCK = threading.Lock()
_ACTIVE_STOP_EVENT = threading.Event()


def ensure_sumo_assets() -> None:
    """Idempotently generate any missing 1x1, 2x2, or 4x4 SUMO networks and routes."""
    if Path("/usr/share/sumo").exists() and not os.environ.get("SUMO_HOME"):
        os.environ["SUMO_HOME"] = "/usr/share/sumo"
    sumo_home = os.environ.get("SUMO_HOME", "/usr/share/sumo")
    sumo_tools = os.path.join(sumo_home, "tools")
    if Path(sumo_tools).exists() and sumo_tools not in sys.path:
        sys.path.append(sumo_tools)

    required_1x1 = [
        PROJECT_ROOT / "nets" / "1x1" / "single.net.xml",
        PROJECT_ROOT / "nets" / "1x1" / "uniform.rou.xml",
        PROJECT_ROOT / "nets" / "1x1" / "bursty.rou.xml",
        PROJECT_ROOT / "nets" / "1x1" / "rush_hour.rou.xml",
        PROJECT_ROOT / "nets" / "1x1" / "weibull_burr.rou.xml",
    ]
    required_2x2 = [
        PROJECT_ROOT / "nets" / "2x2" / "grid_2x2.net.xml",
        PROJECT_ROOT / "nets" / "2x2" / "uniform_2x2.rou.xml",
        PROJECT_ROOT / "nets" / "2x2" / "rush_hour_2x2.rou.xml",
        PROJECT_ROOT / "nets" / "2x2" / "grid_2x2.sumocfg",
    ]
    required_4x4 = [
        PROJECT_ROOT / "nets" / "4x4" / "grid_4x4.net.xml",
        PROJECT_ROOT / "nets" / "4x4" / "uniform_4x4.rou.xml",
        PROJECT_ROOT / "nets" / "4x4" / "rush_hour_4x4.rou.xml",
        PROJECT_ROOT / "nets" / "4x4" / "grid_4x4.sumocfg",
    ]

    if all(p.exists() for p in (*required_1x1, *required_2x2, *required_4x4)):
        return

    with _ASSET_LOCK:
        # 1x1 network & routes
        net_1x1 = PROJECT_ROOT / "nets" / "1x1" / "single.net.xml"
        net_1x1.parent.mkdir(parents=True, exist_ok=True)
        if not net_1x1.exists():
            subprocess.run(
                [
                    "netgenerate",
                    "--grid",
                    "--grid.number=3",
                    "--grid.length=250",
                    "--default.lanenumber=2",
                    "--tls.guess=true",
                    "--tls.default-type=static",
                    "-o",
                    str(net_1x1),
                ],
                check=True,
            )

        random_trips = Path(sumo_home) / "tools" / "randomTrips.py"
        uniform_1x1 = PROJECT_ROOT / "nets" / "1x1" / "uniform.rou.xml"
        if not uniform_1x1.exists():
            subprocess.run(
                [
                    sys.executable,
                    str(random_trips),
                    "-n",
                    str(net_1x1),
                    "-r",
                    str(uniform_1x1),
                    "-e",
                    "3600",
                    "--period",
                    "1.5",
                    "--fringe-factor",
                    "10",
                    "--seed",
                    "42",
                    "--validate",
                ],
                check=True,
            )

        bursty_1x1 = PROJECT_ROOT / "nets" / "1x1" / "bursty.rou.xml"
        if not bursty_1x1.exists():
            subprocess.run(
                [
                    sys.executable,
                    str(random_trips),
                    "-n",
                    str(net_1x1),
                    "-r",
                    str(bursty_1x1),
                    "-e",
                    "3600",
                    "--binomial",
                    "4",
                    "--period",
                    "1.2",
                    "--fringe-factor",
                    "10",
                    "--seed",
                    "42",
                    "--validate",
                ],
                check=True,
            )

        rush_1x1 = PROJECT_ROOT / "nets" / "1x1" / "rush_hour.rou.xml"
        if not rush_1x1.exists():
            from scripts.generate_rush_hour import generate_rush_hour_routes

            generate_rush_hour_routes(net_path=net_1x1, output_path=rush_1x1)

        wb_1x1 = PROJECT_ROOT / "nets" / "1x1" / "weibull_burr.rou.xml"
        if not wb_1x1.exists():
            from scripts.generate_weibull_burr import generate_weibull_burr_routes

            generate_weibull_burr_routes(net_path=net_1x1, output_path=wb_1x1)

        # 2x2 and 4x4 networks & routes
        if not all(p.exists() for p in required_2x2):
            from scripts.generate_multi_networks import generate_grid

            generate_grid("2x2", grid_number=2, scale_factor=1.0)

        if not all(p.exists() for p in required_4x4):
            from scripts.generate_multi_networks import generate_grid

            generate_grid("4x4", grid_number=4, scale_factor=2.0)


try:
    ensure_sumo_assets()
except Exception as _exc:
    print(f"[flask_app] Warning: deferred SUMO asset generation: {_exc}")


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
        ensure_sumo_assets()
        geom = simulator.get_network_geometry(grid)
        return jsonify(geom)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/api/stream")
def api_stream() -> Response:
    """Stream live 1-second SUMO frames over Server-Sent Events (SSE)."""
    ensure_sumo_assets()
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
            _cleanup_stale_traci_connections()
            yield f"data: {json.dumps({'error': str(exc), 'done': True})}\n\n"

    headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
    return Response(event_stream(), mimetype="text/event-stream", headers=headers)


def _cleanup_stale_traci_connections() -> None:
    """Close any leftover TraCI connections on stream stop or error."""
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


@app.post("/api/stop")
def api_stop() -> Response:
    """Stop the currently active SUMO simulation stream."""
    with _STATE_LOCK:
        _ACTIVE_STOP_EVENT.set()
    _cleanup_stale_traci_connections()
    return jsonify({"status": "stopped"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, threaded=True, debug=False)
