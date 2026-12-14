# City-Scale Adaptive Traffic Signal Control (RL & MARL)

Reinforcement Learning and Multi-Agent Reinforcement Learning (MARL) for Adaptive Traffic Signal Control (ATSC) in **Eclipse SUMO**, scaling from a single signalized intersection (`1x1`) to connected `2x2` (4 intersections) and `4x4` (16 intersections) city grids.

Repository: [`Pulak5/adaptive-traffic-signal-rl`](https://github.com/Pulak5/adaptive-traffic-signal-rl)

---

## Key Highlights

- **Full Algorithmic Progression:** Benchmarks classical **Fixed-Time** and **Max-Pressure** controllers against **Tabular Q-Learning**, **DQN**, **PPO** (`1x1`), and **Parameter-Sharing IPPO / CTDE MAPPO** (`2x2` & `4x4`).
- **Safety-Enforced Signal Control:** Every phase switch automatically enforces a mandatory **3-second yellow clearance** interval (`'G'/'g' -> 'y'`) before activating the next green phase.
- **Neighbor-Aware Green-Wave Coordination:** In `2x2` and `4x4` grids, each intersection observes its 4 cardinal neighbors' active phases and queue ratios, trained with a switch-penalized neighbor-coupled reward.
- **Interactive Simulation Dashboard:** FastAPI + Streamlit web app for live side-by-side controller comparisons and benchmark exploration.

---

## System Architecture

```mermaid
flowchart LR
    SUMO["Eclipse SUMO Engine<br/>(libsumo / traci)"] <-->|Step &amp; Telemetry| ENV["RL / MARL Environments<br/>Gymnasium (1x1) &amp; PettingZoo (2x2, 4x4)"]
    ENV <-->|Observations, Actions, Rewards| AGENTS["Controllers &amp; Agents<br/>Fixed-Time, Max-Pressure,<br/>Tabular Q, DQN, PPO, IPPO, MAPPO"]
    AGENTS -->|Checkpoints &amp; CSVs| EVAL["Evaluation &amp; Plots<br/>results/logs &amp; results/plots"]
    SUMO <-->|Live Headless Runs| API["FastAPI Backend<br/>dashboard/api.py"]
    EVAL -->|Benchmark Tables| API
    API <-->|REST / In-Process Fallback| UI["Streamlit Dashboard<br/>dashboard/app.py"]
```

---

## MDP & Dec-POMDP Formulation

### 1. State / Observation Space (`Box(0.0, 1.0)`)
- **Single Intersection (`1x1`):** Concatenation of normalized incoming halted queue ratios ($q_l / C_{\max}$), normalized lane vehicle densities ($n_l / C_{\max}$), and a one-hot encoding of the active green phase.
- **Multi-Intersection (`2x2` & `4x4`):** Local state concatenated with **4 cardinal neighbor slots (N, S, E, W)**, each encoding the neighbor's one-hot active green phase and mean incoming halted queue ratio (zero-padded at grid boundaries).

### 2. Action Space & Safety Transitions
- **Discrete Green Phase Selection:** Every `decision_interval = 5s`, each agent selects a target green phase $a_t^{(i)} \in \{0, \dots, K-1\}$.
- **Yellow Clearance:** If $a_t^{(i)} \neq a_{t-1}^{(i)}$, the intersection transitions through a `3s` dynamic yellow phase before holding the new green phase for the remaining `2s`.

### 3. Reward Functions
- **Single Intersection (Differential Waiting Time):**
  $$R_t = \frac{W_{t-1} - W_t}{100.0} - 0.01 \cdot Q_t$$
- **Multi-Intersection (Switch-Penalized & Neighbor-Coupled):**
  $$r_i^{\text{local}} = \frac{W_{t-1}^{(i)} - W_t^{(i)}}{100.0} - 0.01 \cdot q_t^{(i)} - 0.03 \cdot \mathbb{I}(a_t^{(i)} \neq a_{t-1}^{(i)})$$
  $$r_i = (1 - \lambda)\, r_i^{\text{local}} + \lambda \, \bar{r}_{\mathcal{N}(i)}, \quad \lambda = 0.25$$

---

## Benchmark Results (3,600s Full-Episode Evaluations)

### 1x1 Single Intersection

| Scenario | Agent | Avg Waiting Time (s) | Avg Queue Length (veh) | Total Throughput (veh) | Avg Travel Time (s) | Phase Switches |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Uniform** | Fixed-Time | 22.05 | 4.31 | 2,326 | 108.71 | 109 |
| **Uniform** | Max-Pressure | 17.62 | 1.67 | 2,326 | 106.06 | 337 |
| **Uniform** | Tabular Q | 17.73 | 1.50 | **2,334** | 104.35 | 517 |
| **Uniform** | DQN | 17.80 | 1.81 | 2,331 | 104.74 | 515 |
| **Uniform** | **PPO** | **17.19** | **1.33** | 2,333 | **103.83** | 705 |
| **Rush Hour** | Fixed-Time | 26.39 | 45.84 | 2,224 | 135.95 | 109 |
| **Rush Hour** | Max-Pressure | 20.95 | 22.01 | 2,404 | **131.46** | 267 |
| **Rush Hour** | Tabular Q | **15.99** | 28.89 | 2,237 | 154.80 | 340 |
| **Rush Hour** | DQN | 16.74 | **13.94** | 2,212 | 193.48 | 597 |
| **Rush Hour** | **PPO** | 16.48 | 15.35 | **2,446** | 135.29 | 493 |
| **Bursty** | Fixed-Time | 23.42 | 6.74 | 2,979 | 113.81 | 109 |
| **Bursty** | Max-Pressure | **18.48** | 2.83 | 2,985 | 108.32 | 389 |
| **Bursty** | Tabular Q | 18.84 | 2.55 | 2,991 | **107.43** | 539 |
| **Bursty** | DQN | 19.75 | 3.42 | **2,993** | 109.81 | 565 |
| **Bursty** | PPO | 18.67 | **2.36** | 2,989 | 107.74 | 699 |

![1x1 Single Intersection Benchmark](results/plots/single_benchmark_comparison.png)

### 2x2 Arterial Grid (4 Intersections)

| Scenario | Agent | Avg Waiting Time (s) | Avg Queue Length (veh) | Total Throughput (veh) | Avg Travel Time (s) | Phase Switches (mean/int) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Uniform** | Fixed-Time | 20.25 | 10.21 | 1,768 | 110.51 | 119.75 |
| **Uniform** | **Max-Pressure** | **7.60** | **3.61** | **1,777** | 95.61 | 287.00 |
| **Uniform** | IPPO | 7.75 | 3.67 | 1,774 | **95.05** | 247.50 |
| **Uniform** | MAPPO | 8.71 | 4.12 | 1,775 | 95.81 | 208.75 |
| **Rush Hour** | Fixed-Time | 33.54 | 35.57 | 2,709 | 155.95 | 119.75 |
| **Rush Hour** | Max-Pressure | **21.42** | 20.56 | 2,714 | 145.25 | 354.25 |
| **Rush Hour** | IPPO | 24.14 | 27.58 | 2,669 | 164.06 | 315.50 |
| **Rush Hour** | **MAPPO** | 22.09 | **20.44** | **2,731** | **139.71** | 309.00 |

![2x2 Grid Benchmark](results/plots/marl_2x2_benchmark.png)

### 4x4 City Grid (16 Intersections)

| Scenario | Agent | Avg Waiting Time (s) | Avg Queue Length (veh) | Total Throughput (veh) | Avg Travel Time (s) | Phase Switches (mean/int) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Uniform** | Fixed-Time | 32.91 | 40.88 | 3,444 | 180.81 | 120.19 |
| **Uniform** | **Max-Pressure** | **11.01** | **11.40** | 3,480 | 145.98 | 264.75 |
| **Uniform** | IPPO | 12.35 | 12.70 | **3,481** | 145.85 | 231.94 |
| **Uniform** | MAPPO | 12.28 | 12.62 | 3,474 | **145.72** | 240.62 |
| **Rush Hour** | Fixed-Time | 44.40 | 122.01 | 5,048 | 240.88 | 120.19 |
| **Rush Hour** | **Max-Pressure** | **20.09** | **41.31** | **5,252** | 187.51 | 345.75 |
| **Rush Hour** | IPPO | 21.06 | 43.82 | 5,196 | **182.36** | 301.00 |
| **Rush Hour** | MAPPO | 21.95 | 45.80 | 5,225 | 190.03 | 304.00 |

![4x4 Grid Benchmark](results/plots/marl_4x4_benchmark.png)

---

## Setup & Usage

### 1. Installation (Ubuntu)

```bash
sudo apt-get update && sudo apt-get install -y sumo sumo-tools sumo-doc
export SUMO_HOME="/usr/share/sumo"

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate Networks & Demand Profiles (`1x1`, `2x2`, `4x4`)

```bash
bash scripts/generate_networks.sh
```

### 3. Train & Evaluate Single-Intersection (`1x1`) Agents

```bash
# Baselines
python scripts/run_fixed_time.py --route-file nets/1x1/uniform.rou.xml --output results/logs/fixed_time_uniform.csv
python scripts/run_max_pressure.py --route-file nets/1x1/uniform.rou.xml --output results/logs/max_pressure_uniform.csv

# RL Agents
python scripts/train_single.py --algo tabular_q --episodes 300 --seed 42
python scripts/train_single.py --algo dqn --timesteps 150000 --seed 42
python scripts/train_single.py --algo ppo --timesteps 150000 --n-envs 4 --seed 42

# Evaluate & Plot
python scripts/evaluate_single.py
```

### 4. Train & Evaluate Multi-Agent (`2x2` & `4x4`) Controllers

```bash
# 2x2 Grid
python scripts/train_marl.py --grid 2x2 --algo ippo --timesteps 150000 --seed 42
python scripts/train_marl.py --grid 2x2 --algo mappo --timesteps 150000 --seed 42
python scripts/evaluate_marl.py --grid 2x2

# 4x4 Grid
python scripts/train_marl.py --grid 4x4 --algo ippo --timesteps 150000 --seed 42
python scripts/train_marl.py --grid 4x4 --algo mappo --timesteps 150000 --seed 42
python scripts/evaluate_marl.py --grid 4x4
```

### 5. Launch Interactive Live Demo Dashboard (Flask)

Start the Flask live simulation & benchmark dashboard:

```bash
PYTHONPATH=. python dashboard/flask_app.py
```

Then open [http://localhost:5000](http://localhost:5000) in your browser.
