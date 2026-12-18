# 2D Formula 1 Autonomous Racing RL System — Max Verstappen 2023 Season Telemetry

A complete, modular Python 2D Formula 1 autonomous racing simulation and Reinforcement Learning (RL) framework built on **real telemetry from Max Verstappen's record-breaking 2023 Formula 1 season** (`#1 Red Bull Racing RB19`).

> **Best model: `checkpoints/reward_v3_finetune_best.pt`** — 85.614 s on unseen Yas Marina (102.3 % of Verstappen's mean pace). Real-time videos of every model and the comparison table are in [`outputs/README.md`](outputs/README.md).

---

## Core Design Guarantees

1. **Exact 2023 Completed Calendar (`22 Circuits × 5 Laps = 110 Valid Race Laps`)**:
   - Uses strictly the **22 completed Grand Prix circuits** from the 2023 FIA Formula One World Championship (cancelled Round 6 Emilia Romagna GP at Imola is excluded).
   - Collects Max Verstappen's **5 fastest valid, green-flag, non-pit, non-deleted race laps per circuit** (`110` expert race laps total) via official 2023 OpenF1 high-frequency telemetry (`location` + `car_data` + `laps` + `stints` + `race_control`) and MultiViewer 2023 circuit coordinate maps.
2. **Strict Unseen Track Generalization (`21 Train / 1 Held-Out Test`)**:
   - **Training Split (`21 Circuits`, `105` Verstappen Laps)**: Round 01 Bahrain through Round 21 Las Vegas.
   - **Held-Out Test Split (`1 Circuit`, `5` Verstappen Laps)**: **Round 22 Yas Marina Circuit (Abu Dhabi Grand Prix)** is completely excluded from expert warm-start demonstrations, vectorized RL rollouts, and hyperparameter selection, with runtime leakage assertions in `dataset.py` and `VectorizedF1Env`.
3. **100% Sensor-Only Navigation (Zero Racing-Line Coordinate Exposure)**:
   - `SensorActor` receives strictly a **53-D ego-centric onboard observation vector** consisting of **21-beam onboard LiDAR distances** (`230°` FOV, `250 m` max range), **21 LiDAR range-rates**, **3 ego-corridor LiDAR geometry descriptors**, and **8 onboard IMU/vehicle states** ($v_x, v_y, \beta, r, a_x, a_y, \delta, u_{\text{long}}$).
   - **No racing-line coordinates, centerline coordinates, world $(X, Y)$ positions, or spline stations $s$ are ever exposed to the policy** (mathematically verified via rigid-body rotation/translation and raceline-corruption invariance in `tests/test_suite.py`).
   - Real Verstappen telemetry and hidden racing-line profiles are used **exclusively during training** (expert-referenced reward shaping + privileged Asymmetric Critic `PrivilegedCritic`) and **post-hoc evaluation**.
4. **Local-CPU Efficiency via Numba JIT**:
   - Analytical 21-beam ray-segment LiDAR intersection, local Frenet projection (handling figure-8 overpasses like Suzuka), and `160 Hz` (`8` substeps per `20 Hz` control step) RB19 single-track aero-tire physics are compiled with `@numba.njit(cache=True, fastmath=True)`, achieving **~1,900–2,000 env steps/sec on a 2-core CPU** without requiring a GPU.

---

## Project Architecture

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
│   │   ├── networks.py                   # SensorActor (53-D -> 2-D) & Asymmetric PrivilegedCritic (58-D)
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
│   └── simulate_2d.py                    # Step 4: Run live 2D Pygame window / export GIF & HTML viewer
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

## Installation & Quickstart (Local Machine)

```bash
# 1. Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Collect & process Max Verstappen's 2023 telemetry (22 circuits x 5 fastest race laps = 110 laps)
#    Cached raw & processed data are already included in data/raw/ and data/processed/.
python3 scripts/collect_data.py

# 3. Train the sensor-only RL policy strictly on the 21 training circuits (Yas Marina held out)
python3 scripts/train_agent.py --timesteps 409600

# 4. Run zero-shot evaluation on unseen Yas Marina Circuit + 22-circuit season benchmark
#    (defaults to checkpoints/reward_v3_finetune_best.pt; override with --checkpoint)
python3 scripts/evaluate_yas_marina.py

# 5. Launch live interactive 2D Pygame simulator on unseen Yas Marina Circuit
#    Keys: [SPACE] Pause | [L] LiDAR Rays | [G] Verstappen Ghost | [R] Hidden Raceline | [C] Camera | [Q] Quit
python3 scripts/simulate_2d.py --circuit yas_marina

# 6. Export the interactive HTML5 simulator and all 5 static figures
python3 scripts/simulate_2d.py --circuit yas_marina --generate-plots --export-html

# 6b. Record a real-time MP4 lap for every main checkpoint (needs ffmpeg) -> outputs/model_recordings/
python3 scripts/record_all_models.py

# 7. Run automated verification test suite
python3 -m unittest tests/test_suite.py -v
```

---

## Observation Space & Asymmetric RL Formulation

### Actor Input (`SensorActor`, 53 Dimensions — Deployed at Test Time)
| Indices | Feature Group | Description |
| :--- | :--- | :--- |
| `0..20` | `lidar_range` (21) | Normalized 21-beam LiDAR wall distances across `[-115°, +115°]` (`max_range = 250 m`) |
| `21..41` | `lidar_rate` (21) | Per-beam time-derivative $\dot{r}_i$ capturing closing speed toward corners & walls |
| `42..44` | `lidar_geom` (3) | Longest-open-corridor bearing angle, left/right wall balance, forward cone clearance |
| `45..52` | `ego_state` (8) | Longitudinal speed $v_x$, lateral speed $v_y$, slip angle $\beta$, yaw rate $r$, $a_x$, $a_y$, steering angle $\delta$, longitudinal actuator state |

### Training-Only Critic (`PrivilegedCritic`, 58 Dimensions — Discarded at Test Time)
During PPO updates on the 21 training circuits, the value network receives the 53-D sensor observation concatenated with 5 training-only telemetry features (speed delta to Verstappen's 5-lap mean, current & 80 m-ahead Verstappen reference speed, lateral offset from Verstappen's racing line, and heading delta) to reduce value-function variance without leaking any coordinates to `SensorActor`.

---

## Quantitative Results

All numbers below are for the main model **`checkpoints/reward_v3_finetune_best.pt`**, produced by `python scripts/evaluate_yas_marina.py` (written to `outputs/evaluation_summary.json` and `outputs/all_22_circuits_benchmark.csv`).

### 1. Zero-Shot Generalization & Ablation on Unseen Held-Out Yas Marina Circuit (R22 Abu Dhabi GP)

Max Verstappen's 2023 Abu Dhabi GP 5 fastest valid race laps:
- **Best Race Lap**: `86.993 s` (Lap 45)
- **5-Lap Mean ± SD**: `87.553 s ± 0.300 s` (`S1: 17.573 s`, `S2: 37.861 s`, `S3: 32.119 s`)

| Policy Variant | Lap Completed | Track Progress | Lap Time (s) | Pace vs. VER Mean5 | Speed Correlation ($r$) | Emergent Raceline MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Untrained Random Policy (fixed seed 0) | No (DNF) | `2.3%` | — | — | `-0.992` | `1.82 m` |
| Pure PPO from Scratch | Yes (`100%`) | `100.0%` | `100.909 s` | `86.8%` | `0.909` | `1.18 m` |
| Supervised Warm-Start Only (`0` RL steps) | No (DNF) | `26.6%` | — | — | `0.880` | `1.17 m` |
| Expert-Guided PPO (before reward v2–v3) | Yes (`100%`) | `100.0%` | `87.811 s` | `99.7%` | `0.959` | `1.07 m` |
| **Reward-v3 Fine-tuned PPO — `reward_v3_finetune_best.pt` (main model)** | **Yes (`100%`)** | **`100.0%`** | **`85.614 s`** | **`102.3%`** | **`0.961`** | **`1.03 m`** |

- **Sector Breakdown on Unseen Yas Marina** (reward v3 model):
  - **Sector 1**: `18.029 s` vs. Verstappen `17.573 s` (`+0.456 s`)
  - **Sector 2** (long straights + chicane braking): `35.867 s` vs. Verstappen `37.861 s` (**`-1.995 s`**)
  - **Sector 3** (technical hotel complex): `31.718 s` vs. Verstappen `32.119 s` (**`-0.400 s`**)
  - **Full lap**: `85.614 s` vs. Verstappen mean `87.553 s` (**`-1.939 s`**) and best `86.993 s` (**`-1.379 s`**)
- **Emergent Racing Line & Robustness**: racing-line coordinates are hidden from the policy, yet it stays within **`1.03 m` MAE** of Verstappen's real line on Yas Marina, and completes **`10/10` (`100%`)** arbitrary mid-corner/straight zero-shot spawns (`86.050 s ± 0.400 s`).

### 2. Full 2023 Season Benchmark (`22/22` Completed Circuits — `100%` Completion)

| Round & Grand Prix | Split | RL Lap (s) | VER 5-Lap Mean (s) | VER Best (s) | Pace vs. VER | Speed Corr ($r$) | Raceline MAE (m) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| R01 Bahrain GP | Train | `87.375` | `96.335` | `96.236` | `110.3%` | `0.976` | `1.27` |
| R02 Saudi Arabian GP | Train | `97.010` | `92.223` | `91.906` | `95.1%` | `0.905` | `0.81` |
| R03 Australian GP | Train | `80.387` | `80.564` | `80.342` | `100.2%` | `0.950` | `0.89` |
| R04 Azerbaijan GP | Train | `101.256` | `104.502` | `104.232` | `103.2%` | `0.959` | `0.77` |
| R05 Miami GP | Train | `86.795` | `90.247` | `89.708` | `104.0%` | `0.982` | `1.07` |
| R06 Monaco GP | Train | `76.020` | `76.680` | `76.604` | `100.9%` | `0.944` | `1.00` |
| R07 Spanish GP | Train | `74.116` | `77.244` | `76.330` | `104.2%` | `0.966` | `1.08` |
| R08 Canadian GP | Train | `71.747` | `75.718` | `75.594` | `105.5%` | `0.988` | `0.80` |
| R09 Austrian GP | Train | `65.526` | `67.984` | `67.012` | `103.8%` | `0.982` | `0.96` |
| R10 British GP | Train | `85.461` | `90.471` | `90.275` | `105.9%` | `0.987` | `1.23` |
| R11 Hungarian GP | Train | `75.143` | `81.256` | `80.504` | `108.1%` | `0.965` | `1.16` |
| R12 Belgian GP | Train | `104.404` | `109.829` | `108.922` | `105.2%` | `0.963` | `1.01` |
| R13 Dutch GP | Train | `74.741` | `74.025` | `73.889` | `99.0%` | `0.946` | `1.10` |
| R14 Italian GP | Train | `79.937` | `85.391` | `85.240` | `106.8%` | `0.973` | `0.68` |
| R15 Singapore GP | Train | `87.793` | `96.763` | `96.575` | `110.2%` | `0.974` | `0.76` |
| R16 Japanese GP | Train | `92.933` | `95.248` | `94.183` | `102.5%` | `0.909` | `0.98` |
| R17 Qatar GP | Train | `85.168` | `85.069` | `84.319` | `99.9%` | `0.917` | `1.06` |
| R18 United States GP | Train | `93.746` | `100.134` | `100.028` | `106.8%` | `0.968` | `1.29` |
| R19 Mexico City GP | Train | `72.639` | `81.890` | `81.644` | `112.7%` | `0.981` | `0.94` |
| R20 São Paulo GP | Train | `69.161` | `73.644` | `73.422` | `106.5%` | `0.979` | `1.13` |
| R21 Las Vegas GP | Train | `90.320` | `95.835` | `95.614` | `106.1%` | `0.985` | `0.75` |
| **R22 Abu Dhabi GP (Yas Marina)** | **HELD-OUT TEST** | **`85.614`** | **`87.553`** | **`86.993`** | **`102.3%`** | **`0.961`** | **`1.03`** |

21 training circuits: completion `100%`, mean pace `104.6%` of Verstappen, mean speed correlation `0.962`, mean raceline MAE `0.99 m`.

*(Note: On heavy-fuel tire-management races such as Bahrain, Montreal, Singapore, Austin, and Mexico City, Verstappen's race-stint pace includes fuel mass and thermal tire management, allowing the constant-grip RB19 simulation model to slightly exceed race-stint average speed while closely matching Verstappen's braking/throttle profile correlations $r = 0.96\text{–}0.98$.)*

---

## Generated Visualizations

1. `outputs/interactive_yas_marina_sim.html` — Standalone interactive HTML5 2D racing simulator & telemetry replay dashboard (Play/Pause, Playback Speed, Follow/Overview Camera, Live 21-Beam LiDAR Rays, Verstappen Ghost Car, Optional Hidden Raceline Inspection).
2. `outputs/model_recordings/*.mp4` — Real-time full-lap recordings of each checkpoint on unseen Yas Marina Circuit (main: `reward_v3_finetune_best`).
3. `outputs/figures/01_2023_season_22_circuits_atlas.png` — All 22 completed 2023 F1 circuits colored by Max Verstappen's speed telemetry (`21` Train + `R22 Yas Marina` Held-Out Test).
4. `outputs/figures/02_lidar_and_sensor_architecture.png` — Onboard 21-beam LiDAR geometry at Yas Marina Turn 6 Hairpin & 53-D sensor-only Asymmetric PPO architecture.
5. `outputs/figures/03_rl_training_progression.png` — Reward-v3 fine-tune training progression across the 21 circuits (vs. Pure PPO from Scratch), critic value loss, and Yas Marina ablation of all model variants.
6. `outputs/figures/04_yas_marina_zero_shot_telemetry.png` — Unseen Yas Marina zero-shot telemetry comparison: emergent racing line (`MAE = 1.03 m`), speed/throttle/brake traces, sector times, and G-G traction circle.
7. `outputs/figures/05_season_22_circuits_benchmark.png` — Complete 22-circuit lap-time benchmark and pace / speed-correlation per circuit for the reward v3 model.
