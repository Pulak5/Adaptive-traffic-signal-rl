# Adaptive Traffic Signal Control (ATSC) — RL

Reinforcement Learning and baseline controllers for Adaptive Traffic Signal Control using Eclipse SUMO (`libsumo` / `traci`).

## Prerequisites (Ubuntu)

1. Install Eclipse SUMO and set `SUMO_HOME`:
   ```bash
   sudo apt-get update && sudo apt-get install -y sumo sumo-tools sumo-doc
   export SUMO_HOME="/usr/share/sumo"
   ```
   Consider adding `export SUMO_HOME="/usr/share/sumo"` to your `~/.bashrc`.

2. Create and activate a Python 3.10+ virtual environment, then install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

## Step 1: Network Generation & Fixed-Time Baseline

1. Generate the 1x1 signalized intersection network (`nets/1x1/single.net.xml`) along with uniform and bursty traffic demand profiles:
   ```bash
   bash scripts/generate_networks.sh
   ```

2. Run the fixed-time traffic signal baseline and log KPIs to `results/logs/fixed_time_baseline.csv`:
   ```bash
   python scripts/run_fixed_time.py
   ```

   Optional flags:
   - `--route-file nets/1x1/bursty.rou.xml` — evaluate under bursty demand
   - `--green-duration 30 --yellow-duration 3` — customize phase durations
   - `--steps 3600` — set simulation horizon in seconds
   - `--gui` — launch `sumo-gui` via `traci` instead of headless `libsumo`
   - `--output results/logs/custom_run.csv` — specify output CSV path

## Repository Structure

```text
adaptive-traffic-signal-rl/
├── nets/          # SUMO networks and demand configurations (1x1, 2x2, 4x4)
├── envs/          # Custom Gymnasium / PettingZoo environments
├── agents/        # Baseline and RL traffic signal controllers
├── evaluation/    # Metrics tracking and simulation evaluation harness
├── scripts/       # Network generation and experiment runner scripts
├── dashboard/     # Visualization and monitoring dashboard
└── results/       # Checkpoints, CSV logs, and plots
```
