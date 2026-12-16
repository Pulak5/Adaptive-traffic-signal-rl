"""Hugging Face Spaces entrypoint mounting Flask + SUMO UI onto FastAPI/Gradio."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["GRADIO_SSR_MODE"] = "false"
os.environ.setdefault("SUMO_HOME", "/usr/share/sumo")
if os.path.isdir("/usr/share/sumo/tools") and "/usr/share/sumo/tools" not in sys.path:
    sys.path.append("/usr/share/sumo/tools")

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gradio as gr
import uvicorn
from a2wsgi import WSGIMiddleware
from fastapi import FastAPI

try:
    import spaces
except Exception:
    spaces = None  # type: ignore[assignment]

from dashboard.flask_app import app as flask_app
from dashboard.flask_app import ensure_sumo_assets

ensure_sumo_assets()


def _noop_gpu(fn):  # type: ignore[no-untyped-def]
    return fn


_gpu_decorator = spaces.GPU if (spaces is not None and hasattr(spaces, "GPU")) else _noop_gpu


@_gpu_decorator
def _spaces_gpu_hook() -> str:
    """ZeroGPU registration hook for Hugging Face Spaces."""
    return "ATSC SUMO Engine Ready"


fastapi_app = FastAPI(title="Adaptive Traffic Signal Control — HF Space")


@fastapi_app.get("/healthz")
def healthz() -> dict[str, str]:
    """Lightweight health check endpoint."""
    return {"status": "ok"}


with gr.Blocks(title="ATSC Live Simulation") as demo:
    gr.Markdown(
        "# Adaptive Traffic Signal Control (RL & MARL)\n"
        "The live HiDPI HTML5 Canvas & SSE simulation dashboard is mounted at "
        "[`/`](/).\n\n"
        f"- `SUMO_HOME`: `{os.environ.get('SUMO_HOME', 'unset')}`\n"
        "- Backend: Flask + Eclipse SUMO (`libsumo` / `traci`)"
    )
    trigger_btn = gr.Button("Check Engine Status")
    status_out = gr.Textbox(label="Engine Status", value="ATSC SUMO Engine Ready")
    trigger_btn.click(fn=_spaces_gpu_hook, outputs=status_out)

demo.launch = lambda *args, **kwargs: None  # type: ignore[method-assign]
try:
    fastapi_app = gr.mount_gradio_app(fastapi_app, demo, path="/gradio", ssr_mode=False)
except TypeError:
    fastapi_app = gr.mount_gradio_app(fastapi_app, demo, path="/gradio")

fastapi_app.mount("/", WSGIMiddleware(flask_app))


if __name__ == "__main__":
    uvicorn.run(fastapi_app, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
