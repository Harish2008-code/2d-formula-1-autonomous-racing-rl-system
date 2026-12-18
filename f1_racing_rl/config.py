"""Central configuration for 2023 F1 circuits, RB19 vehicle physics, LiDAR, and RL."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
VIDEOS_DIR = OUTPUTS_DIR / "videos"

TEST_CIRCUIT_ID = "yas_marina"
DRIVER_NUMBER = 1
DRIVER_CODE = "VER"
SEASON_YEAR = 2023
LAPS_PER_CIRCUIT = 5
TOTAL_CIRCUITS = 22
TOTAL_EXPERT_LAPS = TOTAL_CIRCUITS * LAPS_PER_CIRCUIT  # 110 laps


@dataclass(frozen=True)
class CircuitSpec:
    """Metadata for each of the 22 completed Grand Prix circuits of the 2023 F1 season."""

    round_number: int
    circuit_id: str
    gp_name: str
    circuit_name: str
    country: str
    session_key: int
    circuit_key: int
    official_length_m: float
    track_width_m: float
    is_test: bool = False


# All 22 completed 2023 Formula 1 World Championship circuits (Imola was cancelled due to flooding)
CIRCUITS_2023: Tuple[CircuitSpec, ...] = (
    CircuitSpec(1, "bahrain", "Bahrain Grand Prix", "Bahrain International Circuit", "Bahrain", 7953, 63, 5412.0, 15.0),
    CircuitSpec(2, "jeddah", "Saudi Arabian Grand Prix", "Jeddah Corniche Circuit", "Saudi Arabia", 7779, 149, 6174.0, 12.5),
    CircuitSpec(3, "melbourne", "Australian Grand Prix", "Albert Park Circuit", "Australia", 7787, 10, 5278.0, 13.5),
    CircuitSpec(4, "baku", "Azerbaijan Grand Prix", "Baku City Circuit", "Azerbaijan", 9070, 144, 6003.0, 12.0),
    CircuitSpec(5, "miami", "Miami Grand Prix", "Miami International Autodrome", "United States", 9078, 151, 5412.0, 14.0),
    CircuitSpec(6, "monaco", "Monaco Grand Prix", "Circuit de Monaco", "Monaco", 9094, 22, 3337.0, 10.5),
    CircuitSpec(7, "catalunya", "Spanish Grand Prix", "Circuit de Barcelona-Catalunya", "Spain", 9102, 15, 4657.0, 14.0),
    CircuitSpec(8, "montreal", "Canadian Grand Prix", "Circuit Gilles-Villeneuve", "Canada", 9110, 23, 4361.0, 12.5),
    CircuitSpec(9, "spielberg", "Austrian Grand Prix", "Red Bull Ring", "Austria", 9118, 19, 4318.0, 14.0),
    CircuitSpec(10, "silverstone", "British Grand Prix", "Silverstone Circuit", "United Kingdom", 9126, 2, 5891.0, 15.0),
    CircuitSpec(11, "hungaroring", "Hungarian Grand Prix", "Hungaroring", "Hungary", 9133, 4, 4381.0, 13.0),
    CircuitSpec(12, "spa", "Belgian Grand Prix", "Circuit de Spa-Francorchamps", "Belgium", 9141, 7, 7004.0, 14.5),
    CircuitSpec(13, "zandvoort", "Dutch Grand Prix", "Circuit Zandvoort", "Netherlands", 9149, 55, 4259.0, 12.5),
    CircuitSpec(14, "monza", "Italian Grand Prix", "Autodromo Nazionale Monza", "Italy", 9157, 39, 5793.0, 13.5),
    CircuitSpec(15, "singapore", "Singapore Grand Prix", "Marina Bay Street Circuit", "Singapore", 9165, 61, 4940.0, 12.5),
    CircuitSpec(16, "suzuka", "Japanese Grand Prix", "Suzuka International Racing Course", "Japan", 9173, 46, 5807.0, 13.5),
    CircuitSpec(17, "lusail", "Qatar Grand Prix", "Lusail International Circuit", "Qatar", 9221, 150, 5419.0, 14.5),
    CircuitSpec(18, "austin", "United States Grand Prix", "Circuit of the Americas", "United States", 9213, 9, 5513.0, 15.0),
    CircuitSpec(19, "mexico_city", "Mexico City Grand Prix", "Autódromo Hermanos Rodríguez", "Mexico", 9181, 65, 4304.0, 13.5),
    CircuitSpec(20, "interlagos", "São Paulo Grand Prix", "Autódromo José Carlos Pace", "Brazil", 9205, 14, 4309.0, 13.5),
    CircuitSpec(21, "las_vegas", "Las Vegas Grand Prix", "Las Vegas Strip Circuit", "United States", 9189, 152, 6201.0, 14.0),
    CircuitSpec(
        22,
        "yas_marina",
        "Abu Dhabi Grand Prix",
        "Yas Marina Circuit",
        "United Arab Emirates",
        9197,
        70,
        5281.0,
        14.5,
        is_test=True,
    ),
)

CIRCUIT_BY_ID = {c.circuit_id: c for c in CIRCUITS_2023}
TRAIN_CIRCUITS = tuple(c for c in CIRCUITS_2023 if not c.is_test)
TEST_CIRCUITS = tuple(c for c in CIRCUITS_2023 if c.is_test)


@dataclass(frozen=True)
class PhysicsConfig:
    """2023 Ground-Effect Formula 1 (Red Bull RB19 class) 2D dynamic vehicle parameters."""

    dt: float = 0.05                    # Control step (20 Hz)
    substeps: int = 8                   # Physics integration at 160 Hz (0.00625 s)
    mass_kg: float = 835.0              # Car + driver + mid-stint fuel mass
    yaw_inertia: float = 1280.0         # Iz (kg * m^2)
    lf_m: float = 1.95                  # CG to front axle (m)
    lr_m: float = 1.65                  # CG to rear axle (m)
    car_length_m: float = 5.60
    car_width_m: float = 2.00
    collision_margin_m: float = 0.85    # Half-width clearance to wall before crash

    # Powertrain & Brakes
    max_power_w: float = 745_000.0      # ~1000 BHP ICE + MGU-K
    max_speed_mps: float = 98.5         # ~355 km/h rev/drag ceiling
    min_speed_mps: float = 5.0          # Minimum forward creep speed

    # Aerodynamics
    air_density: float = 1.225
    cl_a: float = 5.60                  # Ground-effect RB19 downforce C_L * A (m^2)
    cd_a: float = 1.15                  # Drag area C_D * A (m^2)
    rolling_resist_n: float = 320.0

    # Tire Grip & Steering
    mu_lat_base: float = 2.15           # Pirelli C2/C3 warm slick lateral friction
    mu_long_drive: float = 1.72         # Rear traction limit coefficient
    mu_long_brake: float = 2.10         # Carbon-carbon braking friction coefficient
    cornering_stiffness_f: float = 185_000.0  # N/rad front axle
    cornering_stiffness_r: float = 215_000.0  # N/rad rear axle
    max_steer_rad: float = 0.42         # ~24 deg max front wheel angle (Monaco hairpin)
    steer_tau_s: float = 0.060          # Steering actuator first-order lag
    long_tau_s: float = 0.050           # Throttle/brake actuator lag


@dataclass(frozen=True)
class LidarConfig:
    """21-beam onboard 2D LiDAR sensor configuration."""

    ray_angles_deg: Tuple[float, ...] = (
        -115.0, -90.0, -70.0, -52.0, -38.0, -26.0, -18.0, -12.0, -7.0, -3.0,
        0.0,
        3.0, 7.0, 12.0, 18.0, 26.0, 38.0, 52.0, 70.0, 90.0, 115.0,
    )
    max_range_m: float = 250.0
    grid_cell_size_m: float = 30.0

    @property
    def num_rays(self) -> int:
        return len(self.ray_angles_deg)


@dataclass(frozen=True)
class RLConfig:
    """Hyperparameters for Asymmetric Actor-Critic PPO training."""

    obs_dim: int = 53                   # 21 LiDAR + 21 LiDAR rate + 3 LiDAR geom + 8 ego states
    priv_dim: int = 5                   # Training-only critic context (NEVER seen by actor)
    action_dim: int = 2                 # [steer_cmd, longitudinal_cmd] in [-1, 1]^2
    hidden_dims: Tuple[int, int] = (256, 256)

    # PPO parameters
    gamma: float = 0.992
    gae_lambda: float = 0.95
    clip_eps: float = 0.20
    actor_lr: float = 2.5e-4
    critic_lr: float = 5.0e-4
    entropy_coef: float = 0.004
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    ppo_epochs: int = 6
    minibatch_size: int = 512
    num_envs: int = 16
    rollout_steps: int = 256            # 16 * 256 = 4096 transitions per PPO update
