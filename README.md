# Adaptive Traffic Signal Control — City-Scale Traffic Optimization

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![SUMO](https://img.shields.io/badge/Eclipse%20SUMO-1.18%2B-228B22)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29%2B-0081A7)
![PettingZoo](https://img.shields.io/badge/PettingZoo-1.24%2B-6B4C9A)
![Flask](https://img.shields.io/badge/Flask-3.0%2B-000000?logo=flask&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

End-to-end Reinforcement Learning and Multi-Agent Reinforcement Learning (MARL) framework for Adaptive Traffic Signal Control (ATSC) in **Eclipse SUMO**. The project scales from a single 4-way intersection (`1x1`) to interconnected `2x2` (4 intersections) and `4x4` (16 intersections) urban road networks, benchmarked against analytical **Fixed-Time** and **Max-Pressure** controllers and served through a real-time **Flask + HTML5 Canvas** simulation dashboard.

---

## Key Highlights

- **Multi-Scale Algorithmic Progression:** Implements and benchmarks **Tabular Q-Learning**, **DQN**, **PPO** (vectorized `SubprocVecEnv`), **Parameter-Sharing IPPO**, and **CTDE MAPPO** across three traffic demand regimes (`Uniform`, `Tidal Rush-Hour`, and `Stochastic Bursty`).
- **Analytical Traffic Engineering Baselines:** Evaluates every RL agent against cyclic **Fixed-Time** and queue-backpressure **Max-Pressure** controllers under identical 3,600-second simulation horizons with vehicle teleportation disabled (`time-to-teleport="-1"`).
- **Structurally Safe Signal Control:** Every phase switch enforces a mandatory **3-second yellow clearance interval** (`'G'/'g' -> 'y'`) inside the environment step before activating the requested green phase.
- **Neighbor-Aware Green-Wave Coordination:** In `2x2` and `4x4` grids, each intersection observes its 4 cardinal neighbors' active phases and queue densities, trained with a switch-penalized neighbor-coupled reward ($\lambda = 0.25$) to coordinate arterial corridors.
- **Real-Time Flask Live Simulation & Benchmark Dashboard:** Streams tick-by-tick vehicle trajectories, queue states, and red/yellow/green signal heads over Server-Sent Events (SSE) to a HiDPI HTML5 Canvas with interactive zoom/pan and intersection focus.

---

## System Architecture

```mermaid
flowchart LR
    SUMO["Eclipse SUMO Engine<br>libsumo and traci"] -->|"State and Telemetry"| ENV["RL and MARL Environments<br>Gymnasium and PettingZoo"]
    ENV -->|"Safe Phase Actions"| SUMO
    ENV -->|"Observations and Rewards"| AGENTS["Controllers and Agents<br>Fixed-Time, Max-Pressure, Q, DQN, PPO, IPPO, MAPPO"]
    AGENTS -->|"Selected Phases"| ENV
    AGENTS -->|"Checkpoints and Metrics"| EVAL["Benchmark Suite<br>CSVs and Matplotlib Plots"]
    SUMO -->|"SSE Frame Stream"| FLASK["Flask Web Server<br>dashboard/flask_app.py"]
    EVAL -->|"Precomputed Benchmarks"| FLASK
    FLASK -->|"Live Canvas and Charts"| UI["Browser Dashboard<br>HiDPI HTML5 Canvas and Chart.js"]
```

---

## Problem Formulation (MDP & Dec-POMDP)

### Observation Space
- **Single Intersection (`1x1`):** Normalized incoming lane halted vehicle ratios ($q_l / C_{\max}$), total lane vehicle ratios ($n_l / C_{\max}$), and one-hot active green phase encoding (`Box(0.0, 1.0)`).
- **Multi-Intersection (`2x2` & `4x4`):** Local lane queue/density vector + local one-hot phase + 4 cardinal neighbors' (`N, S, E, W`) active green phases and mean incoming queue ratios. MAPPO's centralized critic additionally receives the concatenated global grid state + one-hot agent ID during training.

### Action Space
- Discrete green phase selection $a_t \in \{0, \dots, K-1\}$ executed at $\Delta t = 5\text{s}$ decision intervals with automatic `3s` yellow clearance transition whenever $a_t \neq a_{t-1}$.

### Reward Functions
- **Single Intersection Differential Waiting Time:**
  $$R_t = \frac{W_{t-1} - W_t}{100.0} - 0.01 \sum_{l \in \text{In}} q_l(t)$$

- **Multi-Intersection Switch-Penalized Coupled Reward:**
  $$r_i^{\text{local}}(t) = \frac{W_{t-1}^{(i)} - W_t^{(i)}}{100.0} - 0.01 q_t^{(i)} - 0.03 \cdot \mathbb{I}(a_t^{(i)} \neq a_{t-1}^{(i)})$$
  $$r_i(t) = (1 - \lambda) r_i^{\text{local}}(t) + \lambda \frac{1}{\vert{}\mathcal{N}(i)\vert{}} \sum_{j \in \mathcal{N}(i)} r_j^{\text{local}}(t), \quad \lambda = 0.25$$

---

## Benchmark Results & Visual Comparisons

All controllers are evaluated deterministically over full 3,600-second episodes (`time-to-teleport="-1"`). RL/MARL agents are trained only on `Uniform` traffic and evaluated **zero-shot** on `Rush Hour` and `Bursty` demand surges.

### 1x1 Single Intersection (3,600s)

| Scenario | Agent | Avg Waiting Time (s) | Avg Queue Length (veh) | Total Throughput (veh) | Avg Travel Time (s) | Phase Switches |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Uniform** | Fixed-Time | 22.05 | 4.31 | 2326 | 108.71 | 109 |
| **Uniform** | Max-Pressure | 17.62 | 1.67 | 2326 | 106.06 | 337 |
| **Uniform** | Tabular Q | 17.73 | 1.50 | **2334** | 104.35 | 517 |
| **Uniform** | DQN | 17.80 | 1.81 | 2331 | 104.74 | 515 |
| **Uniform** | **PPO** | **17.19** | **1.33** | 2333 | **103.83** | 705 |
| **Rush Hour** *(Zero-Shot)* | Fixed-Time | 26.39 | 45.84 | 2224 | 135.95 | 109 |
| **Rush Hour** *(Zero-Shot)* | Max-Pressure | 20.95 | 22.01 | 2404 | **131.46** | 267 |
| **Rush Hour** *(Zero-Shot)* | Tabular Q | **15.99** | 28.89 | 2237 | 154.80 | 340 |
| **Rush Hour** *(Zero-Shot)* | DQN | 16.74 | **13.94** | 2212 | 193.48 | 597 |
| **Rush Hour** *(Zero-Shot)* | **PPO** | 16.48 | 15.35 | **2446** | 135.29 | 493 |
| **Bursty** *(Zero-Shot)* | Fixed-Time | 23.42 | 6.74 | 2979 | 113.81 | 109 |
| **Bursty** *(Zero-Shot)* | Max-Pressure | **18.48** | 2.83 | 2985 | 108.32 | 389 |
| **Bursty** *(Zero-Shot)* | Tabular Q | 18.84 | 2.55 | 2991 | **107.43** | 539 |
| **Bursty** *(Zero-Shot)* | DQN | 19.75 | 3.42 | **2993** | 109.81 | 565 |
| **Bursty** *(Zero-Shot)* | **PPO** | 18.67 | **2.36** | 2989 | 107.74 | 699 |

![Single Intersection Benchmark](results/plots/single_benchmark_comparison.png)

### 2x2 Multi-Intersection Grid (4 Intersections, 3,600s)

| Scenario | Agent | Avg Waiting Time (s) | Avg Queue Length (veh) | Total Throughput (veh) | Avg Travel Time (s) | Phase Switches *(mean/int)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Uniform** | Fixed-Time | 20.25 | 10.21 | 1768 | 110.51 | 119.75 |
| **Uniform** | Max-Pressure | **7.60** | **3.61** | **1777** | 95.61 | 287.00 |
| **Uniform** | **IPPO** | 7.75 | 3.67 | 1774 | **95.05** | 247.50 |
| **Uniform** | **MAPPO** | 8.71 | 4.12 | 1775 | 95.81 | 208.75 |
| **Rush Hour** *(Zero-Shot)* | Fixed-Time | 33.54 | 35.57 | 2709 | 155.95 | 119.75 |
| **Rush Hour** *(Zero-Shot)* | Max-Pressure | **21.42** | 20.56 | 2714 | 145.25 | 354.25 |
| **Rush Hour** *(Zero-Shot)* | IPPO | 24.14 | 27.58 | 2669 | 164.06 | 315.50 |
| **Rush Hour** *(Zero-Shot)* | **MAPPO** | 22.09 | **20.44** | **2731** | **139.71** | 309.00 |

![2x2 MARL Benchmark](results/plots/marl_2x2_benchmark.png)

### 4x4 City Grid (16 Intersections, 3,600s)

| Scenario | Agent | Avg Waiting Time (s) | Avg Queue Length (veh) | Total Throughput (veh) | Avg Travel Time (s) | Phase Switches *(mean/int)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Uniform** | Fixed-Time | 32.91 | 40.88 | 3444 | 180.81 | 120.19 |
| **Uniform** | Max-Pressure | **11.01** | **11.40** | 3480 | 145.98 | 264.75 |
| **Uniform** | **IPPO** | 12.35 | 12.70 | **3481** | 145.85 | 231.94 |
| **Uniform** | **MAPPO** | 12.28 | 12.62 | 3474 | **145.72** | 240.62 |
| **Rush Hour** *(Zero-Shot)* | Fixed-Time | 44.40 | 122.01 | 5048 | 240.88 | 120.19 |
| **Rush Hour** *(Zero-Shot)* | Max-Pressure | **20.09** | **41.31** | **5252** | 187.51 | 345.75 |
| **Rush Hour** *(Zero-Shot)* | **IPPO** | 21.06 | 43.82 | 5196 | **182.36** | 301.00 |
| **Rush Hour** *(Zero-Shot)* | **MAPPO** | 21.95 | 45.80 | 5225 | 190.03 | 304.00 |

![4x4 MARL Benchmark](results/plots/marl_4x4_benchmark.png)

### Comparison with Literature — Genders & Razavi (2016) (`DQTSCA`)

We faithfully reproduced **Genders & Razavi (2016)** (*"Using a Deep Reinforcement Learning Agent for Traffic Signal Control"*, `arXiv:1611.01142`) and benchmarked it head-to-head against our improved **Hybrid Spatial-1D-CNN PPO (`DTSE-1D-CNN-PPO`)** across all four traffic regimes (including the paper's non-Poisson **Inverse Weibull + Burr Type XII** arrival distribution):

- **Genders & Razavi (2016) `DTSE-2D-CNN-DQN`:** Applies 2D convolutions across unaligned incoming lanes over `75m` DTSE presence/speed matrices, trained with vanilla online DQN (RMSprop) and a delay-only reward (`(prev_wait - curr_wait) / 100.0`).
- **Ours Improved `DTSE-1D-CNN-PPO`:** Applies **per-lane 1D longitudinal spatial convolutions** along each lane's upstream cell sequence, fuses them with macroscopic queue/density telemetry, and optimizes with **PPO + GAE** under a starvation-aware, switch-penalized reward (`fair_hybrid`).

On the paper's non-Poisson **`Weibull-Burr (Paper 2016)`** demand, **`Ours Improved (DTSE-1D-CNN-PPO)`** achieves **-90.9% lower queue length** (`69.52 -> 6.33` vehicles) and **+43.7% higher throughput** (`1,615 -> 2,321` vehicles) compared to `Genders-2016 (DTSE-2D-CNN-DQN)`.

| Scenario | Agent | Avg Waiting Time (s) | Avg Queue Length (veh) | Total Throughput (veh) | Avg Travel Time (s) | Phase Switches |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Uniform** | Fixed-Time | 22.37 | 4.53 | 2326 | 111.76 | 109 |
| **Uniform** | Max-Pressure | 17.62 | 1.67 | 2326 | 106.06 | 337 |
| **Uniform** | Our MLP-DQN | 18.06 | 1.88 | 2329 | 107.31 | 517 |
| **Uniform** | **Our MLP-PPO** | **17.37** | **1.44** | 2330 | 106.60 | 703 |
| **Uniform** | Genders-2016 (DTSE-2D-CNN-DQN) | 17.84 | 1.75 | **2333** | **103.99** | 400 |
| **Uniform** | Ours Improved (DTSE-1D-CNN-PPO) | 17.62 | 1.90 | **2333** | 106.35 | 394 |
| **Rush Hour** | Fixed-Time | 26.39 | 45.84 | 2224 | 135.95 | 109 |
| **Rush Hour** | Max-Pressure | 20.95 | 22.01 | 2404 | 131.46 | 267 |
| **Rush Hour** | Our MLP-DQN | 19.34 | 15.80 | 2271 | 192.08 | 584 |
| **Rush Hour** | **Our MLP-PPO** | 16.29 | **15.71** | **2471** | 132.70 | 490 |
| **Rush Hour** | Genders-2016 (DTSE-2D-CNN-DQN) | 22.59 | 60.75 | 1784 | 121.79 | 210 |
| **Rush Hour** | Ours Improved (DTSE-1D-CNN-PPO) | **13.17** | 63.07 | 1662 | **79.82** | 142 |
| **Bursty** | Fixed-Time | 23.42 | 6.74 | 2979 | 113.81 | 109 |
| **Bursty** | **Max-Pressure** | **18.48** | 2.83 | 2985 | 108.32 | 389 |
| **Bursty** | Our MLP-DQN | 20.04 | 3.68 | 2980 | 112.63 | 563 |
| **Bursty** | Our MLP-PPO | 18.95 | **2.58** | 2983 | 110.90 | 696 |
| **Bursty** | Genders-2016 (DTSE-2D-CNN-DQN) | 19.43 | 3.23 | **2994** | **107.68** | 394 |
| **Bursty** | Ours Improved (DTSE-1D-CNN-PPO) | 20.58 | 4.28 | 2982 | 112.33 | 389 |
| **Weibull-Burr (Paper 2016)** | Fixed-Time | 14.82 | 9.49 | **2326** | 60.42 | 109 |
| **Weibull-Burr (Paper 2016)** | **Max-Pressure** | **6.78** | **4.20** | 2325 | 52.50 | 400 |
| **Weibull-Burr (Paper 2016)** | Our MLP-DQN | 21.69 | 24.90 | 2176 | 166.94 | 513 |
| **Weibull-Burr (Paper 2016)** | Our MLP-PPO | 7.00 | 4.42 | 2320 | 57.07 | 661 |
| **Weibull-Burr (Paper 2016)** | Genders-2016 (DTSE-2D-CNN-DQN) | 10.49 | 69.52 | 1615 | **46.40** | 180 |
| **Weibull-Burr (Paper 2016)** | **Ours Improved (DTSE-1D-CNN-PPO)** | 10.05 | 6.33 | 2321 | 59.80 | 455 |

![Paper vs Ours Comparison](results/plots/paper_vs_ours_comparison.png)

### Key Engineering Insights

1. **PPO Generalizes Under Zero-Shot Surges:** On `1x1` Rush Hour, PPO achieves the highest throughput (`2,446` vehicles) and maintains low travel time (`135.29s`), whereas off-policy DQN suffers directional starvation (`193.48s` travel time and `2,212` throughput).
2. **CTDE MAPPO Prevents Downstream Spillbacks:** On `2x2` Rush Hour, MAPPO's centralized critic coordinates upstream/downstream intersections, achieving the lowest travel time (`139.71s` vs. IPPO's `164.06s`), lowest queue length (`20.44` veh), and highest throughput (`2,731` veh).
3. **City-Scale Queue Reduction Without Thrashing:** On the `4x4` grid under Rush Hour surges, IPPO and MAPPO cut network-wide queues by **~63%** (`122.01 -> 43.82` vehicles) while executing **12–13% fewer phase switches** than Max-Pressure (`301–304` vs. `345.75`).

---

## Project Structure

```text
Adaptive-traffic-signal-rl/
├── agents/
│   ├── fixed_time.py            # 1x1 Fixed-Time baseline controller
│   ├── max_pressure.py          # 1x1 Max-Pressure backpressure controller
│   ├── tabular_q.py             # Discretized Tabular Q-Learning agent
│   ├── dqn_agent.py             # Stable-Baselines3 DQN wrapper
│   ├── ppo_agent.py             # Vectorized Stable-Baselines3 PPO wrapper
│   ├── multi_baselines.py       # Multi-grid Fixed-Time & Max-Pressure policies
│   └── marl_agent.py            # PyTorch Parameter-Sharing IPPO & CTDE MAPPO
├── envs/
│   ├── reward_functions.py      # Modular waiting-time & queue reward functions
│   ├── sumo_single_env.py       # 1x1 Gymnasium environment (libsumo/traci)
│   └── sumo_multi_env.py        # 2x2 & 4x4 PettingZoo ParallelEnv
├── evaluation/
│   ├── metrics.py               # Step-level & episode KPI tracker
│   └── evaluator.py             # Baseline simulation harness
├── dashboard/
│   ├── flask_app.py             # Flask + SSE server
│   ├── sim_streamer.py          # Live SUMO frame streamer & geometry extractor
│   ├── templates/index.html     # Glassmorphic Live Demo & Benchmark UI
│   └── static/
│       ├── css/style.css        # Deep-slate dark theme
│       └── js/sim_canvas.js     # HiDPI HTML5 Canvas + Chart.js telemetry
├── nets/
│   ├── 1x1/                     # Single intersection config & demand profiles
│   ├── 2x2/                     # 2x2 arterial grid config & demand profiles
│   └── 4x4/                     # 4x4 city grid config & demand profiles
├── scripts/
│   ├── generate_networks.sh     # End-to-end 1x1, 2x2, 4x4 network generator
│   ├── generate_rush_hour.py    # 1x1 tidal rush-hour demand generator
│   ├── generate_multi_networks.py # 2x2 & 4x4 grid & demand generator
│   ├── run_fixed_time.py        # 1x1 Fixed-Time runner
│   ├── run_max_pressure.py      # 1x1 Max-Pressure runner
│   ├── verify_env.py            # Gymnasium check_env validation
│   ├── train_single.py          # Train Tabular Q, DQN, or PPO
│   ├── evaluate_single.py       # Evaluate & plot 1x1 benchmarks
│   ├── train_marl.py            # Train IPPO or MAPPO on 2x2 / 4x4
│   └── evaluate_marl.py         # Evaluate & plot 2x2 / 4x4 benchmarks
├── results/
│   ├── checkpoints/             # Saved .npz, .zip, and .pt checkpoints
│   ├── logs/                    # Benchmark & training CSVs
│   └── plots/                   # High-resolution comparison figures
├── requirements.txt
└── README.md
```

---

## Quickstart Guide

### 1. Installation (Ubuntu)

```bash
sudo apt update && sudo apt install -y sumo sumo-tools
export SUMO_HOME="/usr/share/sumo"

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Network & Demand Generation

```bash
bash scripts/generate_networks.sh
```

### 3. Single-Intersection (`1x1`) Training & Evaluation

```bash
# Analytical Baselines
python scripts/run_fixed_time.py --route-file nets/1x1/uniform.rou.xml --output results/logs/fixed_time_uniform.csv
python scripts/run_max_pressure.py --route-file nets/1x1/uniform.rou.xml --output results/logs/max_pressure_uniform.csv

# RL Agents
python scripts/train_single.py --algo tabular_q --episodes 300 --seed 42
python scripts/train_single.py --algo dqn --timesteps 150000 --seed 42
python scripts/train_single.py --algo ppo --timesteps 150000 --n-envs 4 --seed 42

# Benchmark & Plots
python scripts/evaluate_single.py
```

### 4. Multi-Intersection MARL (`2x2` & `4x4`) Training & Evaluation

```bash
# 2x2 Arterial Grid
python scripts/train_marl.py --grid 2x2 --algo ippo --timesteps 150000 --seed 42
python scripts/train_marl.py --grid 2x2 --algo mappo --timesteps 150000 --seed 42
python scripts/evaluate_marl.py --grid 2x2

# 4x4 City Grid
python scripts/train_marl.py --grid 4x4 --algo ippo --timesteps 150000 --seed 42
python scripts/train_marl.py --grid 4x4 --algo mappo --timesteps 150000 --seed 42
python scripts/evaluate_marl.py --grid 4x4
```

### 5. Launch the Flask Live Simulation Dashboard

```bash
PYTHONPATH=. python dashboard/flask_app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser to run live animated simulations with interactive zoom/pan, junction focus, real-time telemetry charts, and benchmark exploration.
