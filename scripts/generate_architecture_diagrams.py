"""Generate 300-DPI system and neural architecture diagrams for README.md."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def _draw_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    border_color: str,
    face_color: str = "#1e293b",
    title_size: float = 12.0,
    body_size: float = 10.5,
) -> None:
    """Draw a rounded dark-slate card with a colored header accent."""
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.35,rounding_size=1.4",
        linewidth=2.0,
        edgecolor=border_color,
        facecolor=face_color,
        zorder=2,
    )
    ax.add_patch(patch)

    # Header bar
    ax.text(
        x + w / 2.0,
        y + h - 3.2,
        title,
        ha="center",
        va="top",
        fontsize=title_size,
        fontweight="bold",
        color=border_color,
        zorder=3,
    )

    body = "\n".join(lines)
    ax.text(
        x + w / 2.0,
        y + (h - 6.0) / 2.0,
        body,
        ha="center",
        va="center",
        fontsize=body_size,
        color="#e2e8f0",
        linespacing=1.42,
        zorder=3,
    )


def _draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = "#94a3b8",
    label: str | None = None,
    label_offset: tuple[float, float] = (0.0, 1.8),
) -> None:
    """Draw a crisp directional arrow with optional centered label."""
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>,head_length=7,head_width=4.5",
        linewidth=2.0,
        color=color,
        zorder=4,
    )
    ax.add_patch(arr)
    if label:
        mx = (start[0] + end[0]) / 2.0 + label_offset[0]
        my = (start[1] + end[1]) / 2.0 + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#cbd5e1",
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="#0f172a",
                edgecolor="none",
                alpha=0.9,
            ),
            zorder=5,
        )


def generate_system_architecture(out_path: Path) -> None:
    """Generate 4-stage high-resolution System Architecture diagram."""
    fig, ax = plt.subplots(figsize=(15, 7.5), facecolor="#0f172a")
    ax.set_facecolor("#0f172a")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(
        50,
        95.5,
        "Adaptive Traffic Signal Control — End-to-End System Architecture",
        ha="center",
        va="center",
        fontsize=15.5,
        fontweight="bold",
        color="#f8fafc",
    )
    ax.text(
        50,
        91.2,
        "Eclipse SUMO Microsimulation  |  Gymnasium & PettingZoo  |  RL & CTDE MARL  |  Flask + HiDPI Canvas",
        ha="center",
        va="center",
        fontsize=11,
        color="#94a3b8",
    )

    # 4 Main Stage Cards
    _draw_card(
        ax,
        x=2.5,
        y=22,
        w=21,
        h=62,
        title="1. Traffic Microsimulation\n(Eclipse SUMO)",
        lines=[
            "Topologies:",
            "• 1x1 Single (B1)",
            "• 2x2 Grid (4 TLS)",
            "• 4x4 City Grid (16 TLS)",
            "",
            "Demand Regimes:",
            "• Uniform / Bursty",
            "• Tidal Rush-Hour",
            "• Weibull-Burr (2016)",
            "",
            "Engine:",
            "• Lazy libsumo / traci",
            "• No teleport (-1)",
        ],
        border_color="#38bdf8",
    )

    _draw_card(
        ax,
        x=27,
        y=22,
        w=21,
        h=62,
        title="2. RL / MARL & Spatial\nEnvironments",
        lines=[
            "Gymnasium (1x1):",
            "• SingleIntersectionEnv",
            "• DTSESingleEnv",
            "  (75m grid, 5m cells)",
            "",
            "PettingZoo (2x2, 4x4):",
            "• MultiIntersectionEnv",
            "• 4-Neighbor Graph",
            "  (N, S, E, W context)",
            "",
            "Safety Enforcement:",
            "• 5s decision interval",
            "• Mandatory 3s yellow",
        ],
        border_color="#10b981",
    )

    _draw_card(
        ax,
        x=51.5,
        y=22,
        w=21.5,
        h=62,
        title="3. Controllers &\nLearning Agents",
        lines=[
            "Classical Baselines:",
            "• Fixed-Time",
            "• Max-Pressure",
            "",
            "Single-Agent RL:",
            "• Tabular Q-Learning",
            "• MLP-DQN & MLP-PPO",
            "• Genders-2016 2D-CNN",
            "• Ours DTSE-1D-CNN-PPO",
            "",
            "Multi-Agent RL:",
            "• Parameter-Shared IPPO",
            "• CTDE MAPPO",
        ],
        border_color="#a78bfa",
    )

    _draw_card(
        ax,
        x=76.5,
        y=22,
        w=21,
        h=62,
        title="4. Evaluation &\nLive Visualization",
        lines=[
            "Benchmark Suite:",
            "• 3,600s deterministic",
            "• 5 Traffic KPIs",
            "• CSV logs & 300-DPI",
            "  comparison plots",
            "",
            "Flask + SSE Dashboard:",
            "• dashboard/flask_app.py",
            "• 1s live frame stream",
            "• HiDPI HTML5 Canvas",
            "• Zoom / Pan / Focus",
            "• Chart.js telemetry",
        ],
        border_color="#f59e0b",
    )

    # Arrows between stages
    _draw_arrow(ax, (23.8, 56), (26.7, 56), color="#38bdf8", label="State", label_offset=(0, 3.0))
    _draw_arrow(ax, (26.7, 46), (23.8, 46), color="#10b981", label="Phase", label_offset=(0, -3.2))

    _draw_arrow(ax, (48.3, 56), (51.2, 56), color="#10b981", label="Obs/R", label_offset=(0, 3.0))
    _draw_arrow(ax, (51.2, 46), (48.3, 46), color="#a78bfa", label="Action", label_offset=(0, -3.2))

    _draw_arrow(ax, (73.3, 53), (76.2, 53), color="#f59e0b", label="KPIs", label_offset=(0, 3.0))

    # Bottom feedback bar
    _draw_card(
        ax,
        x=2.5,
        y=4.5,
        w=95,
        h=11,
        title="Real-Time Streaming Loop (Flask Server-Sent Events)",
        lines=[
            "SUMO (libsumo/traci)  ──[1s vehicle positions, speeds & R/Y/G signals]──▶  sim_streamer.py  ──[SSE]──▶  HiDPI Canvas & Chart.js"
        ],
        border_color="#38bdf8",
        face_color="#131c31",
        title_size=11.0,
        body_size=10.5,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#0f172a")
    plt.close(fig)


def generate_dtse_model_architecture(out_path: Path) -> None:
    """Generate side-by-side Genders-2016 vs. DTSE-1D-CNN-PPO architecture diagram."""
    fig, ax = plt.subplots(figsize=(16, 8.8), facecolor="#0f172a")
    ax.set_facecolor("#0f172a")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(
        50,
        96,
        "Neural Architecture Comparison: Genders & Razavi (2016) vs. DTSE-1D-CNN-PPO",
        ha="center",
        va="center",
        fontsize=15.5,
        fontweight="bold",
        color="#f8fafc",
    )

    # Outer containers
    left_panel = FancyBboxPatch(
        (2, 4),
        45.5,
        88,
        boxstyle="round,pad=0.4,rounding_size=1.8",
        linewidth=2.0,
        edgecolor="#f59e0b",
        facecolor="#131c31",
        zorder=1,
    )
    right_panel = FancyBboxPatch(
        (52.5, 4),
        45.5,
        88,
        boxstyle="round,pad=0.4,rounding_size=1.8",
        linewidth=2.0,
        edgecolor="#10b981",
        facecolor="#131c31",
        zorder=1,
    )
    ax.add_patch(left_panel)
    ax.add_patch(right_panel)

    ax.text(
        24.75,
        89,
        "Baseline: Genders & Razavi (2016) DTSE-2D-CNN-DQN",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#f59e0b",
    )
    ax.text(
        75.25,
        89,
        "Ours Improved: DTSE-1D-CNN-PPO (DTSEHybridExtractor)",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#10b981",
    )

    # ---- LEFT PANEL: Genders-2016 ----
    _draw_card(
        ax,
        x=4.5,
        y=72,
        w=18.5,
        h=12.5,
        title="Presence Matrix",
        lines=["Shape: (B, 1, L, 15)", "75m / 5m cells"],
        border_color="#f59e0b",
        title_size=11,
        body_size=10,
    )
    _draw_card(
        ax,
        x=26.5,
        y=72,
        w=18.5,
        h=12.5,
        title="Speed Matrix",
        lines=["Shape: (B, 1, L, 15)", "v / v_max in [0, 1]"],
        border_color="#f59e0b",
        title_size=11,
        body_size=10,
    )

    _draw_card(
        ax,
        x=4.5,
        y=50,
        w=18.5,
        h=16,
        title="2D CNN Stream A",
        lines=["Conv2d(1->16, 4x4, s=2)", "ReLU", "Conv2d(16->32, 2x2, s=1)", "ReLU -> Flatten (576)"],
        border_color="#f59e0b",
        title_size=10.5,
        body_size=9.5,
    )
    _draw_card(
        ax,
        x=26.5,
        y=50,
        w=18.5,
        h=16,
        title="2D CNN Stream B",
        lines=["Conv2d(1->16, 4x4, s=2)", "ReLU", "Conv2d(16->32, 2x2, s=1)", "ReLU -> Flatten (576)"],
        border_color="#f59e0b",
        title_size=10.5,
        body_size=9.5,
    )

    _draw_card(
        ax,
        x=4.5,
        y=31,
        w=40.5,
        h=12.5,
        title="Fusion + Q-Head (Vanilla Online DQN)",
        lines=[
            "Concat [Stream A (576), Stream B (576), Phase (P)]",
            "Linear(1152+P -> 128) -> ReLU -> Linear(128 -> 64) -> ReLU -> Linear(64 -> |A|)",
        ],
        border_color="#f59e0b",
        title_size=10.5,
        body_size=9.5,
    )

    _draw_card(
        ax,
        x=4.5,
        y=8,
        w=40.5,
        h=17,
        title="Training & Limitations",
        lines=[
            "• Optimizer: RMSprop (lr=2.5e-4, gamma=0.95)",
            "• Reward: Delay-only (W_t-1 - W_t) / 100",
            "• Limitation: 2D kernels mix unaligned lanes;",
            "  no starvation or phase-thrashing penalty",
        ],
        border_color="#ef4444",
        title_size=10.5,
        body_size=9.5,
    )

    _draw_arrow(ax, (13.75, 72), (13.75, 66.5), color="#f59e0b")
    _draw_arrow(ax, (35.75, 72), (35.75, 66.5), color="#f59e0b")
    _draw_arrow(ax, (13.75, 50), (18.0, 44.0), color="#f59e0b")
    _draw_arrow(ax, (35.75, 50), (31.5, 44.0), color="#f59e0b")
    _draw_arrow(ax, (24.75, 31), (24.75, 25.5), color="#ef4444")

    # ---- RIGHT PANEL: Ours Improved DTSE-1D-CNN-PPO ----
    _draw_card(
        ax,
        x=55,
        y=72,
        w=21,
        h=12.5,
        title="Stacked Spatial DTSE",
        lines=["Shape: (B, 2, L, 15)", "Reshaped: (B*L, 2, 15)"],
        border_color="#38bdf8",
        title_size=10.5,
        body_size=9.5,
    )
    _draw_card(
        ax,
        x=78,
        y=72,
        w=17.5,
        h=12.5,
        title="Macro + Phase Aux",
        lines=["Halted & Density (2L)", "Phase One-Hot (P)"],
        border_color="#a78bfa",
        title_size=10.5,
        body_size=9.5,
    )

    _draw_card(
        ax,
        x=55,
        y=51,
        w=25,
        h=15,
        title="Per-Lane 1D Spatial CNN",
        lines=[
            "Conv1d(2->16, k=3, pad=1) + ReLU",
            "Conv1d(16->16, k=3, s=2, pad=1) + ReLU",
            "Flatten -> (B, 128L)  [1024 for L=8]",
        ],
        border_color="#38bdf8",
        title_size=10.5,
        body_size=9.5,
    )

    _draw_card(
        ax,
        x=55,
        y=34.5,
        w=40.5,
        h=11,
        title="Multi-Modal Feature Fusion (DTSEHybridExtractor)",
        lines=["Concat [Spatial (128L), Aux (2L+P)] -> Linear(128L+2L+P -> 128) + ReLU"],
        border_color="#10b981",
        title_size=10.5,
        body_size=9.5,
    )

    _draw_card(
        ax,
        x=55,
        y=19.5,
        w=19.5,
        h=10.5,
        title="Actor Head pi(a|s)",
        lines=["MLP [128, 128] Tanh", "Linear(128 -> |A|)"],
        border_color="#10b981",
        title_size=10.5,
        body_size=9.5,
    )
    _draw_card(
        ax,
        x=76,
        y=19.5,
        w=19.5,
        h=10.5,
        title="Critic Head V(s)",
        lines=["MLP [128, 128] Tanh", "Linear(128 -> 1)"],
        border_color="#a78bfa",
        title_size=10.5,
        body_size=9.5,
    )

    _draw_card(
        ax,
        x=55,
        y=6.5,
        w=40.5,
        h=9.5,
        title="Weibull-Burr (2016) Benchmark Gain vs. Genders-2016",
        lines=["-90.9% Avg Queue Length (69.52 -> 6.33 veh)   |   +43.7% Throughput (1,615 -> 2,321 veh)"],
        border_color="#10b981",
        face_color="#064e3b",
        title_size=10.5,
        body_size=9.8,
    )

    _draw_arrow(ax, (65.5, 72), (65.5, 66.5), color="#38bdf8")
    _draw_arrow(ax, (67.5, 51), (67.5, 46.0), color="#38bdf8")
    _draw_arrow(ax, (86.75, 72), (86.75, 46.0), color="#a78bfa")
    _draw_arrow(ax, (68.0, 34.5), (64.75, 30.5), color="#10b981")
    _draw_arrow(ax, (82.0, 34.5), (85.75, 30.5), color="#a78bfa")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#0f172a")
    plt.close(fig)


def main() -> None:
    """Generate both 300-DPI architecture diagrams into results/plots/."""
    plots_dir = Path("results/plots")
    sys_path = plots_dir / "system_architecture.png"
    dtse_path = plots_dir / "dtse_model_architecture.png"

    generate_system_architecture(sys_path)
    generate_dtse_model_architecture(dtse_path)
    print(f"Saved: {sys_path}")
    print(f"Saved: {dtse_path}")


if __name__ == "__main__":
    main()
