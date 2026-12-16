"""Hugging Face Spaces entrypoint mounting Flask + SUMO UI onto FastAPI/Gradio."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Configure SUMO_HOME and tools path when running in Linux containers / HF Spaces
if Path("/usr/share/sumo").exists() and not os.environ.get("SUMO_HOME"):
    os.environ["SUMO_HOME"] = "/usr/share/sumo"

sumo_tools = os.path.join(os.environ.get("SUMO_HOME", "/usr/share/sumo"), "tools")
if Path(sumo_tools).exists() and sumo_tools not in sys.path:
    sys.path.append(sumo_tools)

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gradio as gr
import uvicorn
from a2wsgi import WSGIMiddleware
from fastapi import FastAPI

from dashboard.flask_app import app as flask_app

fastapi_app = FastAPI(title="Adaptive Traffic Signal Control — HF Space")

with gr.Blocks(title="ATSC Live Simulation") as demo:
    gr.Markdown(
        "# Adaptive Traffic Signal Control (RL & MARL)\n"
        "The live HiDPI HTML5 Canvas & SSE simulation dashboard is mounted at "
        "[`/`](/).\n\n"
        f"- `SUMO_HOME`: `{os.environ.get('SUMO_HOME', 'unset')}`\n"
        "- Backend: Flask + Eclipse SUMO (`libsumo` / `traci`)"
    )

fastapi_app = gr.mount_gradio_app(fastapi_app, demo, path="/gradio")
fastapi_app.mount("/", WSGIMiddleware(flask_app))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", os.environ.get("GRADIO_SERVER_PORT", 7860)))
    uvicorn.run(fastapi_app, host="0.0.0.0", port=port)
