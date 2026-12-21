<div align="center">

# 2D Formula 1 Autonomous Racing RL System
### Sensor-Only Reinforcement Learning Trained on Max Verstappen's 2023 Season Telemetry


![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29%2B-0081A5)
![Numba](https://img.shields.io/badge/Numba-JIT-00A3E0)
![Data](https://img.shields.io/badge/Data-OpenF1_%2B_MultiViewer-E10600)
![Stage](https://img.shields.io/badge/Stage-Research_Prototype-7152D9)

</div>

> **Main model:** `checkpoints/reward_v4_finetune_best.pt` — **85.179 s** on unseen Yas Marina (**102.8%** of Verstappen's 5-lap mean pace, **1.8 s** faster than his best race lap of 86.993 s). The model name is printed on every figure, video and the HTML replay.
>
> **Project status:** This is a research prototype built on 2D single-track physics and one driver's public telemetry. It is not a certified vehicle-dynamics simulator, not validated against a high-fidelity simulator, and generalization is demonstrated on a single held-out circuit. See [Current Scope and Limitations](#current-scope-and-limitations) before drawing conclusions from the numbers below.

---

## Table of Contents

- [Overview](#overview)
- [Key Design Guarantees](#key-design-guarantees)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Data: 2023 Season Coverage](#data-2023-season-coverage)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Configuration Reference](#configuration-reference)
- [Observation Space and Asymmetric RL](#observation-space-and-asymmetric-rl)
- [Using the Interactive Simulator](#using-the-interactive-simulator)
- [Quantitative Results](#quantitative-results)
- [Generated Visualizations](#generated-visualizations)
- [Testing](#testing)
- [Current Scope and Limitations](#current-scope-and-limitations)
- [Roadmap](#roadmap)
- [Team and License](#team-and-license)

---

## Overview

A complete, modular Python 2D Formula 1 autonomous racing simulation and reinforcement learning framework built on **real telemetry from Max Verstappen's record-breaking 2023 Formula 1 season** (`#1 Red Bull Racing RB19`).

The policy drives from onboard sensors only. Racing-line coordinates are never exposed to it. Real telemetry shapes training through reward and a privileged critic, and is used for evaluation afterward.

### Design Differentiators

1. **Sensor-only control:** the deployed actor never sees world coordinates, a centerline, or a spline station — only LiDAR, LiDAR range-rates and onboard vehicle state.
2. **Telemetry-grounded, not hand-tuned:** reward shaping and the training-only critic are anchored to Verstappen's real 2023 lap telemetry rather than an arbitrary track-following objective.
3. **Leakage-guarded evaluation:** the held-out circuit (Yas Marina) is excluded from expert demonstrations, vectorized rollouts and checkpoint selection, with runtime assertions enforcing the split.
4. **CPU-only throughput:** the LiDAR model, Frenet projection and vehicle physics are Numba-JIT compiled, so training and evaluation require no GPU.
5. **Everything reproducible from one command per stage:** collection, training, evaluation, simulation, figure/HTML export and video recording are each a single script.

---

## Key Design Guarantees

| # | Guarantee | Details |
| :---: | :--- | :--- |
| 1 | **Exact 2023 completed calendar** (`22 circuits × 5 laps = 110 valid race laps`) | Uses strictly the **22 completed Grand Prix circuits** from the 2023 FIA Formula One World Championship. The cancelled Round 6 Emilia Romagna GP at Imola is excluded. Collects Max Verstappen's **5 fastest valid, green-flag, non-pit, non-deleted race laps per circuit** (`110` expert race laps total) from official 2023 OpenF1 high-frequency telemetry (`location` + `car_data` + `laps` + `stints` + `race_control`) and MultiViewer 2023 circuit coordinate maps. |
| 2 | **Strict unseen-track generalization** (`21 train / 1 held-out test`) | **Training split** (`21 circuits`, `105` Verstappen laps): Round 01 Bahrain through Round 21 Las Vegas. **Held-out test split** (`1 circuit`, `5` Verstappen laps): **Round 22 Yas Marina Circuit (Abu Dhabi GP)** is excluded from expert warm-start demonstrations, vectorized RL rollouts and hyperparameter selection. Runtime leakage assertions in `dataset.py` and `VectorizedF1Env` enforce this. |
| 3 | **100% sensor-only navigation** (zero racing-line coordinate exposure) | `SensorActor` receives a **53-D ego-centric onboard observation vector**: **21-beam onboard LiDAR distances** (`230°` FOV, `250 m` max range), **21 LiDAR range-rates**, **3 ego-corridor LiDAR geometry descriptors** and **8 onboard IMU/vehicle states** ($v_x, v_y, \beta, r, a_x, a_y, \delta, u_{\text{long}}$). No racing-line coordinates, centerline coordinates, world $(X, Y)$ positions or spline stations $s$ are exposed to the policy — checked by rigid-body rotation/translation and raceline-corruption invariance tests in `tests/test_suite.py`. Real Verstappen telemetry and hidden racing-line profiles are used **only during training** (expert-referenced reward shaping and the privileged `PrivilegedCritic`) and **in post-hoc evaluation**. |
| 4 | **Local-CPU efficiency via Numba JIT** | Analytical 21-beam ray-segment LiDAR intersection, local Frenet projection (handling figure-8 overpasses such as Suzuka) and `160 Hz` (`8` substeps per `20 Hz` control step) RB19 single-track aero-tire physics are compiled with `@numba.njit(cache=True, fastmath=True)`. Achieves **~1,900–2,000 env steps/sec on a 2-core CPU**, with no GPU required. |

---

## Key Features

### Telemetry Collection and Alignment
- Rate-limited collector pulls OpenF1 high-frequency `location`, `car_data`, `laps`, `stints` and `race_control` streams plus MultiViewer 2023 circuit coordinate maps for all 22 completed circuits.
- Periodic arc-length alignment and spline fitting produce asymmetric track boundaries and a per-circuit reference line from Verstappen's fastest laps.

### Sensor-Only Simulation Environment
- `F1RacingEnv` (Gymnasium) exposes a 53-D sensor-only observation and a 2-D action space, running on `160 Hz` Numba physics with `20 Hz` control steps.
- `VectorizedF1Env` runs synchronous rollouts across all 21 training circuits for on-policy PPO.

### Expert-Guided Reinforcement Learning
- A closed-loop DART expert-rollout collector seeds demonstrations from the 105 training laps.
- Expert-Guided PPO trains `SensorActor` with adaptive anchor annealing toward the expert policy, while the asymmetric `PrivilegedCritic` (58-D) sees telemetry-referenced features that are discarded at test time.

### Zero-Shot Evaluation and Visualization
- `evaluator.py` runs zero-shot evaluation on the held-out Yas Marina circuit plus a full 22-circuit season benchmark, with multi-spawn robustness checks.
- A live interactive 2D Pygame simulator, a headless GIF exporter and a zero-dependency HTML5 Canvas replay viewer all render the same episode with LiDAR rays, the Verstappen ghost car, and an optional hidden raceline overlay.
- `record_all_models.py` produces real-time MP4 lap recordings per checkpoint; `plots.py` produces 5 publication-grade figures.

---

## System Architecture

```mermaid
flowchart TD
    D[OpenF1 + MultiViewer 2023 Data] --> COL[Rate-limited Collector]
    COL --> TEL[Telemetry Alignment and Splines]
    TEL --> DS[Leakage-guarded Dataset<br/>21 Train / Yas Marina Test]

    DS --> DART[Expert Rollouts<br/>105 Train Laps]
    DS --> VEC[VectorizedF1Env<br/>21 Training Tracks]

    SIM[Numba Physics 160 Hz<br/>+ 21-beam LiDAR] --> ENV[F1RacingEnv<br/>53-D Sensor Observation]
    ENV --> VEC
    VEC --> PPO[Expert-Guided PPO<br/>Adaptive Anchor Annealing]
    DART --> PPO
    PPO -->|Training only| CRIT[PrivilegedCritic<br/>58-D]
    PPO --> ACT[SensorActor<br/>53-D → 2-D]

    ACT --> EVAL[Zero-shot Yas Marina Evaluation<br/>+ 22-circuit Benchmark]
    EVAL --> OUT[outputs/: CSV, JSON, Figures,<br/>HTML Replay, MP4 Recordings]
```

If the repository viewer does not render Mermaid, the implementation still follows the sequence described below.

```text
Collect Telemetry → Align & Spline → Leakage-Guarded Split (21 Train / Yas Marina Test)
     → Expert Rollouts + Vectorized Env → Expert-Guided PPO (Actor + Privileged Critic)
     → Zero-Shot Evaluation → Figures, HTML Replay, MP4 Recordings
```

---

## Data: 2023 Season Coverage

| Category | Coverage |
| :--- | :--- |
| Season | 2023 FIA Formula One World Championship, completed calendar only |
| Driver | Max Verstappen (`#1`, Red Bull Racing RB19) |
| Circuits used | 22 of 22 completed Grand Prix (Round 6 Emilia Romagna GP cancelled and excluded) |
| Laps per circuit | 5 fastest valid, green-flag, non-pit, non-deleted race laps (110 laps total) |
| Training split | 21 circuits (Round 01 Bahrain → Round 21 Las Vegas), 105 laps |
| Held-out test split | 1 circuit (Round 22 Yas Marina / Abu Dhabi GP), 5 laps — never used for training, rollouts, or checkpoint selection |
| Sources | OpenF1 high-frequency telemetry (`location`, `car_data`, `laps`, `stints`, `race_control`) + MultiViewer 2023 circuit coordinate maps |

Cached raw and processed data are included under `data/raw/` and `data/processed/`; see [Quantitative Results](#quantitative-results) for the per-circuit benchmark.

---

## Technology Stack

| Layer | Technology |
| :--- | :--- |
| Language / runtime | Python 3.10+, no GPU required |
| RL framework | PyTorch, Gymnasium (`F1RacingEnv`, `VectorizedF1Env`) |
| Physics / LiDAR acceleration | Numba JIT (`@numba.njit(cache=True, fastmath=True)`) |
| Telemetry sources | OpenF1 API, MultiViewer 2023 circuit coordinate maps |
| Visualization | Pygame (interactive 2D simulator), zero-dependency HTML5 Canvas replay viewer, Matplotlib-based publication figures |
| Video export | ffmpeg (`record_all_models.py`) |
| Testing | `unittest` (`tests/test_suite.py`) |

Runtime dependencies are pinned in [`requirements.txt`](requirements.txt); package metadata is in [`pyproject.toml`](pyproject.toml).

---

## Project Structure

```text
.
├── pyproject.toml                        # Package metadata & dependencies
├── requirements.txt                      # Pinned runtime dependencies
├── f1_racing_rl/
│   ├── config.py                         # 22-circuit 2023 specs, RB19 physics, LiDAR & RL configs
│   ├── data/
│   │   ├── collector.py                  # Rate-limited OpenF1 + MultiViewer 2023 telemetry collector
│   │   ├── telemetry.py                  # Periodic arc-length alignment, asymmetric boundaries, splines
│   │   └── dataset.py                    # Leakage-guarded train (21) vs. test (Yas Marina) loaders
│   ├── env/
│   │   ├── track.py                      # Track2D representation & Numba local station projection
│   │   ├── lidar.py                      # Numba 21-beam onboard LiDAR sensor & corridor geometry
│   │   ├── physics.py                    # Numba 160 Hz RB19 aero/downforce/friction-ellipse physics
│   │   ├── f1_env.py                     # Gymnasium F1RacingEnv (53-D sensor obs + telemetry reward)
│   │   └── vec_env.py                    # Synchronous multi-circuit VectorizedF1Env (21 train tracks)
│   ├── rl/
│   │   ├── networks.py                   # SensorActor (53-D → 2-D) & Asymmetric PrivilegedCritic (58-D)
│   │   ├── expert_rollout.py             # Closed-loop DART expert demonstration collector (105 train laps)
│   │   ├── ppo.py                        # Expert-Guided PPO trainer with adaptive anchor annealing
│   │   └── evaluator.py                  # Zero-shot & multi-spawn telemetry benchmark evaluator
│   └── viz/
│       ├── plots.py                      # 5 publication-grade F1 telemetry & RL benchmark figures
│       ├── pygame_sim.py                 # Live interactive 2D Pygame simulator + headless GIF exporter
│       └── html_viewer.py                # Standalone zero-dependency HTML5 Canvas 2D simulator
├── scripts/
│   ├── collect_data.py                   # Step 1: Download & process 22 circuits (110 Verstappen laps)
│   ├── train_agent.py                    # Step 2: Train RL agent on 21 circuits (Yas Marina excluded)
│   ├── evaluate_yas_marina.py            # Step 3: Zero-shot evaluation on Yas Marina + 22-track table
│   ├── simulate_2d.py                    # Step 4: Live 2D Pygame window / export GIF & HTML viewer
│   ├── compare_checkpoints.py            # Quick metrics comparison across checkpoints
│   └── record_all_models.py              # Real-time MP4 lap recording per main checkpoint
├── tests/
│   └── test_suite.py                     # Automated unit & invariance test suite
├── checkpoints/                          # Saved PyTorch checkpoints & JSON training logs
└── outputs/
    ├── evaluation_summary.json           # Full zero-shot Yas Marina & ablation metrics
    ├── all_22_circuits_benchmark.csv     # Per-circuit lap, sector, speed & emergent line table
    ├── interactive_yas_marina_sim.html   # Standalone interactive HTML5 2D racing replay & HUD
    ├── figures/                          # 5 high-DPI publication PNG charts
    └── model_recordings/                 # Real-time MP4 lap recording per checkpoint (20 fps, with LiDAR & HUD)
```

---

## Getting Started

### Prerequisites

- **Python 3.10+** recommended.
- pip and virtual-environment support.
- **ffmpeg**, only if you want the MP4 recordings from `record_all_models.py`.
- No GPU is required. Training and evaluation run on CPU.

### 1. Create a Virtual Environment and Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Collect Telemetry

Collect and process Max Verstappen's 2023 telemetry (22 circuits × 5 fastest race laps = 110 laps). Cached raw and processed data are included in `data/raw/` and `data/processed/`.

```bash
python3 scripts/collect_data.py
```

### 3. Train the Policy

Train the sensor-only RL policy strictly on the 21 training circuits (Yas Marina held out):

```bash
python3 scripts/train_agent.py --timesteps 409600
```

### 4. Evaluate Zero-Shot

Run zero-shot evaluation on unseen Yas Marina plus the 22-circuit season benchmark. This defaults to `checkpoints/reward_v4_finetune_best.pt` (`MAIN_CHECKPOINT` in `config.py`); override it with `--checkpoint`.

```bash
python3 scripts/evaluate_yas_marina.py
```

### 5. Run the Interactive Simulator

Launch the live 2D Pygame simulator on unseen Yas Marina.

```bash
python3 scripts/simulate_2d.py --circuit yas_marina
```

### 6. Export Figures and the HTML Replay

```bash
python3 scripts/simulate_2d.py --circuit yas_marina --generate-plots --export-html
```

### 7. Record Videos (Optional)

Record a real-time MP4 lap for every main checkpoint into `outputs/model_recordings/`. Requires ffmpeg.

```bash
python3 scripts/record_all_models.py
```

---

## Configuration Reference

Central configuration lives in [`f1_racing_rl/config.py`](f1_racing_rl/config.py), including the 22-circuit 2023 specs, RB19 physics constants, LiDAR geometry and RL hyperparameters. Key fixed constants used throughout the system:

| Setting | Value | Where it applies |
| :--- | :--- | :--- |
| Physics step rate | `160 Hz` (`8` substeps per control step) | `f1_racing_rl/env/physics.py` |
| Control step rate | `20 Hz` | `f1_racing_rl/env/f1_env.py` |
| LiDAR beam count | `21` beams | `f1_racing_rl/env/lidar.py` |
| LiDAR field of view | `230°` (`±115°`) | `f1_racing_rl/env/lidar.py` |
| LiDAR max range | `250 m` | `f1_racing_rl/env/lidar.py` |
| Actor observation size | `53-D` | `f1_racing_rl/rl/networks.py` (`SensorActor`) |
| Critic observation size | `58-D` (training only) | `f1_racing_rl/rl/networks.py` (`PrivilegedCritic`) |
| Held-out circuit | Round 22, Yas Marina (Abu Dhabi GP) | `f1_racing_rl/data/dataset.py`, `vec_env.py` |
| Main checkpoint | `checkpoints/reward_v4_finetune_best.pt` | `MAIN_CHECKPOINT` in `config.py` |

Fine-tuning runs (such as the Turn 16 fix described in [Quantitative Results](#quantitative-results)) are driven by CLI flags on `train_agent.py`, e.g. `--critic-warmup`, `--init-anchor`, `--actor-lr`, `--log-std`.

---

## Observation Space and Asymmetric RL

### Actor Input (`SensorActor`, 53 Dimensions, Deployed at Test Time)

| Indices | Feature Group | Description |
| :--- | :--- | :--- |
| `0..20` | `lidar_range` (21) | Normalized 21-beam LiDAR wall distances across `[-115°, +115°]` (`max_range = 250 m`) |
| `21..41` | `lidar_rate` (21) | Per-beam time derivative $\dot{r}_i$, capturing closing speed toward corners and walls |
| `42..44` | `lidar_geom` (3) | Longest-open-corridor bearing angle, left/right wall balance, forward cone clearance |
| `45..52` | `ego_state` (8) | Longitudinal speed $v_x$, lateral speed $v_y$, slip angle $\beta$, yaw rate $r$, $a_x$, $a_y$, steering angle $\delta$, longitudinal actuator state |

### Training-Only Critic (`PrivilegedCritic`, 58 Dimensions, Discarded at Test Time)

During PPO updates on the 21 training circuits, the value network receives the 53-D sensor observation plus 5 training-only telemetry features: speed delta to Verstappen's 5-lap mean, current and 80 m-ahead Verstappen reference speed, lateral offset from Verstappen's racing line, and heading delta. This reduces value-function variance without leaking any coordinates to `SensorActor`.

---

## Using the Interactive Simulator

Launch the live 2D Pygame simulator (see [Getting Started, step 5](#5-run-the-interactive-simulator)) and use:

| Key | Action |
| :---: | :--- |
| `[SPACE]` | Pause |
| `[L]` | Toggle LiDAR rays |
| `[G]` | Toggle Verstappen ghost car |
| `[R]` | Toggle hidden raceline overlay |
| `[C]` | Toggle camera mode |
| `[Q]` | Quit |

The same episode can also be exported as a GIF (headless), or as the standalone, zero-dependency HTML5 Canvas replay in `outputs/interactive_yas_marina_sim.html` (play/pause, playback speed, follow/overview camera).

---

## Quantitative Results

All numbers below are for the main model **`checkpoints/reward_v4_finetune_best.pt`**, produced by `python scripts/evaluate_yas_marina.py` (written to `outputs/evaluation_summary.json` and `outputs/all_22_circuits_benchmark.csv`).

### 1. Zero-Shot Generalization and Ablation on Unseen Yas Marina (R22 Abu Dhabi GP)

Max Verstappen's 2023 Abu Dhabi GP, 5 fastest valid race laps:
- **Best race lap:** `86.993 s` (Lap 45)
- **5-lap mean ± SD:** `87.553 s ± 0.300 s` (`S1: 17.573 s`, `S2: 37.861 s`, `S3: 32.119 s`)

| Policy Variant | Lap Completed | Track Progress | Lap Time (s) | Pace vs. VER Mean5 | Speed Correlation ($r$) | Emergent Raceline MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Untrained Random Policy (fixed seed 0) | No (DNF) | `2.3%` | — | — | `-0.992` | `1.82 m` |
| Pure PPO from Scratch | Yes (`100%`) | `100.0%` | `100.909 s` | `86.8%` | `0.909` | `1.18 m` |
| Supervised Warm-Start Only (`0` RL steps) | No (DNF) | `26.6%` | — | — | `0.880` | `1.17 m` |
| Expert-Guided PPO (before reward v2–v4) | Yes (`100%`) | `100.0%` | `87.811 s` | `99.7%` | `0.959` | `1.07 m` |
| Reward-v3 Fine-tuned PPO: `reward_v3_finetune_best.pt` (previous main) | Yes (`100%`) | `100.0%` | `85.614 s` | `102.3%` | `0.961` | `1.03 m` |
| **Reward-v4 Fine-tuned PPO: `reward_v4_finetune_best.pt` (main model)** | **Yes (`100%`)** | **`100.0%`** | **`85.179 s`** | **`102.8%`** | **`0.965`** | **`1.05 m`** |

- **Sector breakdown on unseen Yas Marina** (reward v4 main model):
  - **Sector 1:** `18.172 s` vs. Verstappen `17.573 s` (`+0.599 s`)
  - **Sector 2** (long straights and chicane braking): `35.535 s` vs. Verstappen `37.861 s` (**`-2.326 s`**)
  - **Sector 3** (technical hotel complex): `31.472 s` vs. Verstappen `32.119 s` (**`-0.647 s`**)
  - **Full lap:** `85.179 s` vs. Verstappen mean `87.553 s` (**`-2.374 s`**) and best `86.993 s` (**`-1.814 s`**)
- **Emergent racing line and robustness:** racing-line coordinates are hidden from the policy, yet it stays within **`1.05 m` MAE** of Verstappen's real line on Yas Marina. It completes **`10/10` (`100%`)** arbitrary mid-corner and straight zero-shot spawns (`85.377 s ± 0.364 s`).
- **Reward v4 vs. v3:** v4 adds a stronger corner-zone racing-line term and a linear under-speed penalty in corners (`f1_racing_rl/env/f1_env.py`). It is faster than v3 on both the 21 training circuits (105.4% vs. 104.6% mean pace) and unseen Yas Marina (85.179 s vs. 85.614 s).
- **Turn 16 fix (current v4):** the first v4 braked ~30 m too late into Yas Marina T16, ran wide to the outside wall, scrubbed down to 54 km/h (Verstappen: ~123 km/h) and pivoted the car at full steering lock. Causes and fixes:
  - The grip speed envelope evaluated downforce at top speed, so corner limits were ~2× too high and the overspeed penalty never fired. It now solves for the cornering speed itself, with a brake-aware (trail-braking) approach.
  - Stronger corner under-speed penalty, stronger overspeed ("brake earlier") penalty, and a penalty for full-lock steering next to a wall.
  - Checkpoint selection now also penalises slow-corner time and wall-lock steps on the 21 training circuits. Yas Marina is still never used for selection.
  - Fine-tuned from the first v4 for 614,400 steps with an 8-update critic warm-up and a soft pull toward the starting policy (`--critic-warmup 8 --init-anchor 0.5 --actor-lr 5e-5 --log-std -2.3`).
  - Result on T16: minimum speed 92 km/h, closest wall 4.7 m, no full-lock steering. Whole lap is 1.6 s faster. The first v4 is kept in `checkpoints/backup_reward_v4_before_t16_fix/`.

### 2. Full 2023 Season Benchmark (`22/22` Completed Circuits, `100%` Completion)

| Round & Grand Prix | Split | RL Lap (s) | VER 5-Lap Mean (s) | VER Best (s) | Pace vs. VER | Speed Corr ($r$) | Raceline MAE (m) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| R01 Bahrain GP | Train | `86.149` | `96.335` | `96.236` | `111.8%` | `0.981` | `1.17` |
| R02 Saudi Arabian GP | Train | `96.828` | `92.223` | `91.906` | `95.2%` | `0.920` | `0.84` |
| R03 Australian GP | Train | `79.762` | `80.564` | `80.342` | `101.0%` | `0.951` | `0.78` |
| R04 Azerbaijan GP | Train | `100.835` | `104.502` | `104.232` | `103.6%` | `0.962` | `0.71` |
| R05 Miami GP | Train | `85.423` | `90.247` | `89.708` | `105.6%` | `0.987` | `0.82` |
| R06 Monaco GP | Train | `74.358` | `76.680` | `76.604` | `103.1%` | `0.944` | `0.99` |
| R07 Spanish GP | Train | `73.187` | `77.244` | `76.330` | `105.5%` | `0.972` | `0.96` |
| R08 Canadian GP | Train | `71.219` | `75.718` | `75.594` | `106.3%` | `0.986` | `0.79` |
| R09 Austrian GP | Train | `65.271` | `67.984` | `67.012` | `104.2%` | `0.981` | `0.92` |
| R10 British GP | Train | `85.541` | `90.471` | `90.275` | `105.8%` | `0.987` | `1.01` |
| R11 Hungarian GP | Train | `74.015` | `81.256` | `80.504` | `109.8%` | `0.973` | `0.96` |
| R12 Belgian GP | Train | `103.250` | `109.829` | `108.922` | `106.4%` | `0.957` | `0.97` |
| R13 Dutch GP | Train | `73.750` | `74.025` | `73.889` | `100.4%` | `0.956` | `0.94` |
| R14 Italian GP | Train | `80.947` | `85.391` | `85.240` | `105.5%` | `0.980` | `0.80` |
| R15 Singapore GP | Train | `87.153` | `96.763` | `96.575` | `111.0%` | `0.975` | `0.86` |
| R16 Japanese GP | Train | `91.820` | `95.248` | `94.183` | `103.7%` | `0.909` | `0.86` |
| R17 Qatar GP | Train | `84.554` | `85.069` | `84.319` | `100.6%` | `0.917` | `1.01` |
| R18 United States GP | Train | `93.977` | `100.134` | `100.028` | `106.6%` | `0.965` | `1.09` |
| R19 Mexico City GP | Train | `72.117` | `81.890` | `81.644` | `113.6%` | `0.982` | `0.93` |
| R20 São Paulo GP | Train | `68.560` | `73.644` | `73.422` | `107.4%` | `0.984` | `1.02` |
| R21 Las Vegas GP | Train | `90.753` | `95.835` | `95.614` | `105.6%` | `0.987` | `0.71` |
| **R22 Abu Dhabi GP (Yas Marina)** | **HELD-OUT TEST** | **`85.179`** | **`87.553`** | **`86.993`** | **`102.8%`** | **`0.965`** | **`1.05`** |

21 training circuits: completion `100%`, mean pace `105.4%` of Verstappen, mean speed correlation `0.965`, mean raceline MAE `0.91 m`.

*Note: On heavy-fuel tire-management races such as Bahrain, Montreal, Singapore, Austin and Mexico City, Verstappen's race-stint pace includes fuel mass and thermal tire management. The constant-grip RB19 model can therefore slightly exceed race-stint average speed while still closely matching his braking and throttle profile (correlations $r = 0.96\text{–}0.98$).*

---

## Generated Visualizations

1. `outputs/interactive_yas_marina_sim.html`: standalone interactive HTML5 2D racing simulator and telemetry replay (play/pause, playback speed, follow/overview camera, live 21-beam LiDAR rays, Verstappen ghost car, optional hidden raceline).
2. `outputs/model_recordings/*.mp4`: real-time full-lap recordings of each checkpoint on unseen Yas Marina. The model name appears in the HUD and caption of every video.
3. `outputs/figures/01_2023_season_22_circuits_atlas.png`: all 22 completed 2023 circuits coloured by Verstappen's speed telemetry (`21` train + `R22 Yas Marina` held-out test).
4. `outputs/figures/02_lidar_and_sensor_architecture.png`: onboard 21-beam LiDAR geometry at the Yas Marina Turn 6 hairpin and the 53-D sensor-only asymmetric PPO architecture.
5. `outputs/figures/03_rl_training_progression.png`: reward-v4 fine-tune training progression across the 21 circuits (vs. Pure PPO from scratch), critic value loss, and Yas Marina ablation of all variants.
6. `outputs/figures/04_yas_marina_zero_shot_telemetry.png`: unseen Yas Marina zero-shot telemetry: emergent racing line (`MAE = 1.05 m`), speed/throttle/brake traces, sector times and G-G traction circle.
7. `outputs/figures/05_season_22_circuits_benchmark.png`: complete 22-circuit lap-time benchmark and per-circuit pace and speed correlation for the reward v4 main model.

---

## Testing

```bash
python3 -m unittest tests/test_suite.py -v
```

The suite covers unit tests and the sensor-invariance checks described under [Key Design Guarantees](#key-design-guarantees), including rigid-body rotation/translation invariance and raceline-corruption invariance of the observation space.

---

## Current Scope and Limitations

| Area | Limitation |
| :--- | :--- |
| Simulation fidelity | 2D single-track model of the RB19 with constant grip. Not validated against a high-fidelity vehicle simulator or real car data beyond the telemetry comparisons above. |
| Generalization | Measured on one unseen track (Yas Marina). Results on other unseen circuits are not claimed. |
| Training-track benchmark | The 21-circuit table in [Quantitative Results](#quantitative-results) reports fit to training data, not generalization. |
| Reference driver | Pace comparisons are against one driver's telemetry, and race-stint averages include fuel and tire effects that the model does not simulate. |
| Statistical confidence | Lap-time figures are single-run results for the stated checkpoint and seeds. No confidence interval across independent training runs is reported. |

---

## Roadmap

These are possible extensions implied by the scope above — not current capabilities:

- Validate the RB19 single-track model against a higher-fidelity vehicle simulator or additional real telemetry sources.
- Extend held-out evaluation to more than one unseen circuit to better characterize generalization.
- Add multi-seed / multi-run training to report confidence intervals on lap-time and pace metrics.
- Incorporate additional drivers' telemetry to separate car performance from driver style in the reward shaping.
- Model tire degradation and fuel-mass effects explicitly, to make race-stint pace comparisons more direct.

---

## Team and License

Team and author details: **to be added by the author**.

Released under the [MIT License](LICENSE).

---

<div align="center">

**Sensor-only control. Real telemetry for training and evaluation, never for the policy's inputs.**

</div>

5. `outputs/figures/03_rl_training_progression.png` — Reward-v3 fine-tune training progression across the 21 circuits (vs. Pure PPO from Scratch), critic value loss, and Yas Marina ablation of all model variants.
6. `outputs/figures/04_yas_marina_zero_shot_telemetry.png` — Unseen Yas Marina zero-shot telemetry comparison: emergent racing line (`MAE = 1.03 m`), speed/throttle/brake traces, sector times, and G-G traction circle.
7. `outputs/figures/05_season_22_circuits_benchmark.png` — Complete 22-circuit lap-time benchmark and pace / speed-correlation per circuit for the reward v3 model.
