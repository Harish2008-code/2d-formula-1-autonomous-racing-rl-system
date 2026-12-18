"""Gymnasium-compatible 2D Formula 1 Racing Environment with strict sensor-only observations."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numba as nb
import numpy as np
from gymnasium import spaces

from f1_racing_rl.config import LidarConfig, PhysicsConfig, RLConfig
from f1_racing_rl.env.lidar import (
    LidarSensor2D,
    cast_lidar_rays_numba,
    extract_lidar_geometry_features_numba,
)
from f1_racing_rl.env.physics import step_f1_physics_numba
from f1_racing_rl.env.track import Track2D, project_point_local_numba

_GRIP_SPEED_CACHE: Dict[str, np.ndarray] = {}


def compute_grip_speed_profile(tr: Track2D, p: PhysicsConfig) -> np.ndarray:
    """
    Per-station grip-limited speed envelope for the RB19 model (training-only reference).

    Combines the friction-ellipse cornering limit (with aero downforce) with a backward
    braking pass, so the shaping target is "as fast as this car can physically go here"
    rather than a real race pace that includes fuel mass, tyre management and lift-and-coast.
    Used ONLY for reward/critic shaping - never exposed to the sensor-only actor.
    """
    key = f"{tr.circuit_id}:{p.mu_lat_base:.3f}:{tr.length_m:.1f}"
    cached = _GRIP_SPEED_CACHE.get(key)
    if cached is not None:
        return cached

    g = 9.81
    n = tr.num_stations
    ds = tr.ds_m
    kappa = np.abs(tr.race_kappa)
    v = np.full(n, p.max_speed_mps, dtype=np.float64)

    mask = kappa > 1e-5
    if np.any(mask):
        ay_cap = p.mu_lat_base * (
            g + 0.5 * p.air_density * (v[mask] ** 2) * p.cl_a / p.mass_kg
        )
        v[mask] = np.minimum(v[mask], np.sqrt(ay_cap / kappa[mask]))

    # Backward braking-reachability sweep (two wrap-around passes for convergence)
    for _ in range(2):
        for k in range(n - 1, -1, -1):
            nxt = v[(k + 1) % n]
            a_brk = (
                0.92
                * p.mu_long_brake
                * (g + 0.5 * p.air_density * (nxt * nxt) * p.cl_a / p.mass_kg)
            )
            allow = float(np.sqrt(nxt * nxt + 2.0 * a_brk * ds))
            if allow < v[k]:
                v[k] = allow

    _GRIP_SPEED_CACHE[key] = v
    return v


_CORNER_ZONE_CACHE: Dict[str, np.ndarray] = {}


def compute_corner_zone_mask(
    tr: Track2D, p: PhysicsConfig, lookahead_m: float = 150.0, lookbehind_m: float = 20.0
) -> np.ndarray:
    """
    Per-station flag: True in the approach/braking zone of a corner and through it (training-only).

    A station is in a corner zone when the grip envelope anywhere in the next `lookahead_m`
    (or the last `lookbehind_m`, to cover the exit) is below top speed. This is where the
    entry line matters: the car has to move to the outside BEFORE it starts turning.
    """
    key = f"{tr.circuit_id}:{p.mu_lat_base:.3f}:{tr.length_m:.1f}:{lookahead_m:.0f}"
    cached = _CORNER_ZONE_CACHE.get(key)
    if cached is not None:
        return cached
    v_cap = compute_grip_speed_profile(tr, p)
    n = tr.num_stations
    k_ahead = max(1, int(lookahead_m / tr.ds_m))
    k_behind = max(1, int(lookbehind_m / tr.ds_m))
    limited = v_cap < (p.max_speed_mps - 0.5)
    zone = np.zeros(n, dtype=bool)
    for off in range(-k_behind, k_ahead + 1):
        zone |= np.roll(limited, -off)
    _CORNER_ZONE_CACHE[key] = zone
    return zone


OBS_FEATURE_NAMES: Tuple[str, ...] = (
    tuple(f"lidar_dist_{i:02d}" for i in range(21))
    + tuple(f"lidar_rate_{i:02d}" for i in range(21))
    + ("lidar_open_angle", "lidar_side_balance", "lidar_fwd_cone_min")
    + (
        "ego_vx_norm",
        "ego_vy_norm",
        "ego_slip_angle_norm",
        "ego_yaw_rate_norm",
        "ego_ax_norm",
        "ego_ay_norm",
        "ego_steer_norm",
        "ego_long_act",
    )
)


@nb.njit(cache=True, fastmath=True)
def _clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@nb.njit(cache=True, fastmath=True)
def build_sensor_obs_numba(
    ranges: np.ndarray,
    prev_ranges: np.ndarray,
    ray_angles_rad: np.ndarray,
    max_range: float,
    dt: float,
    vx: float,
    vy: float,
    yaw_rate: float,
    ax: float,
    ay: float,
    steer_angle: float,
    max_steer: float,
    long_act: float,
) -> np.ndarray:
    """
    Construct the 53-D ego-centric onboard observation vector.
    STRICT GUARANTEE: Contains ONLY LiDAR measurements and onboard vehicle states.
    NEVER receives racing-line coordinates, centerline coordinates, world pose, or track station s.
    """
    obs = np.empty(53, dtype=np.float32)
    inv_r = 1.0 / max_range
    inv_rate = 1.0 / (dt * 100.0)

    for i in range(21):
        obs[i] = np.float32(ranges[i] * inv_r)
        rate = (ranges[i] - prev_ranges[i]) * inv_rate
        obs[21 + i] = np.float32(_clamp(rate, -1.5, 1.5))

    open_ang, side_bal, fwd_min = extract_lidar_geometry_features_numba(
        ranges, ray_angles_rad, max_range
    )
    obs[42] = np.float32(open_ang)
    obs[43] = np.float32(side_bal)
    obs[44] = np.float32(fwd_min)

    slip_beta = np.arctan2(vy, max(vx, 1.0))
    obs[45] = np.float32(vx / 100.0)
    obs[46] = np.float32(_clamp(vy / 25.0, -1.5, 1.5))
    obs[47] = np.float32(_clamp(slip_beta / 0.5, -1.5, 1.5))
    obs[48] = np.float32(_clamp(yaw_rate / 2.5, -1.5, 1.5))
    obs[49] = np.float32(_clamp(ax / 50.0, -1.5, 1.5))
    obs[50] = np.float32(_clamp(ay / 50.0, -1.5, 1.5))
    obs[51] = np.float32(_clamp(steer_angle / max_steer, -1.0, 1.0))
    obs[52] = np.float32(_clamp(long_act, -1.0, 1.0))
    return obs


class F1RacingEnv(gym.Env):
    """
    2D Formula 1 Autonomous Racing Environment.
    Supports single-circuit evaluation (e.g. Yas Marina zero-shot test) or multi-circuit training.
    """

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 20}

    def __init__(
        self,
        tracks: List[Track2D] | Track2D,
        physics_cfg: PhysicsConfig = PhysicsConfig(),
        lidar_cfg: LidarConfig = LidarConfig(),
        rl_cfg: RLConfig = RLConfig(),
        random_start: bool = True,
        domain_noise: bool = False,
        max_laps: int = 1,
        max_episode_steps: int = 3600,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.tracks: List[Track2D] = [tracks] if isinstance(tracks, Track2D) else list(tracks)
        assert len(self.tracks) >= 1, "At least one Track2D must be supplied."
        self.p_cfg = physics_cfg
        self.l_cfg = lidar_cfg
        self.rl_cfg = rl_cfg
        self.lidar = LidarSensor2D(lidar_cfg)
        self.random_start = random_start
        self.domain_noise = domain_noise
        self.max_laps = max_laps
        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode

        self.observation_space = spaces.Box(
            low=-2.0, high=2.0, shape=(rl_cfg.obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(rl_cfg.action_dim,), dtype=np.float32
        )

        # Dynamic runtime state
        self.active_track: Track2D = self.tracks[0]
        self.x = 0.0
        self.y = 0.0
        self.psi = 0.0
        self.vx = 40.0
        self.vy = 0.0
        self.yaw_rate = 0.0
        self.steer_angle = 0.0
        self.long_act = 0.0
        self.ax = 0.0
        self.ay = 0.0
        self.gear = 4.0

        self.cur_idx = 0
        self.s_m = 0.0
        self.ey = 0.0
        self.d_left = 7.0
        self.d_right = 7.0
        self.psi_center = 0.0

        self.prev_ranges = np.full(self.l_cfg.num_rays, self.l_cfg.max_range_m, dtype=np.float64)
        self.cur_ranges = np.full(self.l_cfg.num_rays, self.l_cfg.max_range_m, dtype=np.float64)
        self.prev_action = np.zeros(2, dtype=np.float64)
        self._vcap_cache: Dict[str, np.ndarray] = {}

        self.steps = 0
        self.elapsed_time_s = 0.0
        self.total_progress_m = 0.0
        self.sector_1_time_s: Optional[float] = None
        self.sector_2_time_s: Optional[float] = None
        self.grip_scale = 1.0

    def _grip_profile(self) -> np.ndarray:
        """Cached grip-limited speed envelope of the active circuit."""
        tr = self.active_track
        prof = self._vcap_cache.get(tr.circuit_id)
        if prof is None:
            prof = compute_grip_speed_profile(tr, self.p_cfg)
            self._vcap_cache[tr.circuit_id] = prof
        return prof

    def _corner_zone(self) -> np.ndarray:
        """Cached corner approach/through mask of the active circuit (reward shaping only)."""
        tr = self.active_track
        key = "zone:" + tr.circuit_id
        zone = self._vcap_cache.get(key)
        if zone is None:
            zone = compute_corner_zone_mask(tr, self.p_cfg)
            self._vcap_cache[key] = zone
        return zone

    def _compute_privileged_critic(self) -> np.ndarray:
        """Privileged training context ONLY for Asymmetric Critic (never exposed to Actor)."""
        tr = self.active_track
        idx = self.cur_idx
        ahead_idx = (idx + int(80.0 / tr.ds_m)) % tr.num_stations
        v_tot = float(np.hypot(self.vx, self.vy))
        v_exp = float(tr.expert_v_mean[idx])
        v_ahead = float(tr.expert_v_mean[ahead_idx])
        err_race = float(self.ey - tr.raceline_lat[idx])
        dpsi_race = float(np.sin(self.psi - tr.race_psi[idx]))
        return np.array(
            [
                (v_tot - v_exp) / 50.0,
                v_exp / 100.0,
                v_ahead / 100.0,
                err_race / 7.5,
                dpsi_race,
            ],
            dtype=np.float32,
        )

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}

        if "track_index" in opts:
            self.active_track = self.tracks[int(opts["track_index"])]
        else:
            t_idx = int(self.np_random.integers(0, len(self.tracks)))
            self.active_track = self.tracks[t_idx]

        tr = self.active_track
        n = tr.num_stations

        if opts.get("eval_start", False) or not self.random_start:
            start_idx = int(opts.get("start_idx", 0))
            lat_jitter = 0.0
            psi_jitter = 0.0
            # Flying lap start matching Verstappen's start/finish crossing speed
            start_v = float(tr.expert_v_mean[start_idx])
            self.x = float(tr.race_x[start_idx])
            self.y = float(tr.race_y[start_idx])
            self.psi = float(tr.race_psi[start_idx])
            self.grip_scale = 1.0
        else:
            start_idx = int(self.np_random.integers(0, n))
            lat_jitter = float(self.np_random.uniform(-2.0, 2.0))
            psi_jitter = float(self.np_random.uniform(-0.08, 0.08))
            v_ref = float(tr.expert_v_mean[start_idx])
            start_v = float(np.clip(v_ref * self.np_random.uniform(0.75, 1.03), 12.0, 92.0))
            nx = -float(tr.center_ty[start_idx])
            ny = float(tr.center_tx[start_idx])
            base_lat = float(tr.raceline_lat[start_idx]) * float(self.np_random.uniform(0.0, 1.0))
            lat = np.clip(
                base_lat + lat_jitter,
                -float(tr.w_right[start_idx]) + 2.0,
                float(tr.w_left[start_idx]) - 2.0,
            )
            self.x = float(tr.center_x[start_idx]) + lat * nx
            self.y = float(tr.center_y[start_idx]) + lat * ny
            self.psi = float(tr.center_psi[start_idx]) + psi_jitter
            self.grip_scale = float(self.np_random.uniform(0.96, 1.04)) if self.domain_noise else 1.0

        self.vx = start_v
        self.vy = 0.0
        self.yaw_rate = 0.0
        self.steer_angle = 0.0
        self.long_act = 0.2
        self.ax = 0.0
        self.ay = 0.0
        self.gear = float(tr.expert_gear[start_idx])

        (
            self.cur_idx,
            self.s_m,
            self.ey,
            self.d_left,
            self.d_right,
            self.psi_center,
        ) = tr.project(self.x, self.y, start_idx)

        self.cur_ranges = cast_lidar_rays_numba(
            self.x,
            self.y,
            self.psi,
            self.cur_idx,
            self.lidar.ray_angles_rad,
            self.lidar.max_range,
            tr.left_seg_x0,
            tr.left_seg_y0,
            tr.left_seg_x1,
            tr.left_seg_y1,
            tr.right_seg_x0,
            tr.right_seg_y0,
            tr.right_seg_x1,
            tr.right_seg_y1,
        )
        self.prev_ranges = self.cur_ranges.copy()
        self.prev_action = np.array([0.0, 0.2], dtype=np.float64)

        self.steps = 0
        self.elapsed_time_s = 0.0
        self.total_progress_m = 0.0
        self.sector_1_time_s = None
        self.sector_2_time_s = None

        obs = build_sensor_obs_numba(
            self.cur_ranges,
            self.prev_ranges,
            self.lidar.ray_angles_rad,
            self.lidar.max_range,
            self.p_cfg.dt,
            self.vx,
            self.vy,
            self.yaw_rate,
            self.ax,
            self.ay,
            self.steer_angle,
            self.p_cfg.max_steer_rad,
            self.long_act,
        )

        info = {
            "circuit_id": tr.circuit_id,
            "s_m": self.s_m,
            "speed_mps": self.vx,
            "d_left_m": self.d_left,
            "d_right_m": self.d_right,
            "privileged_critic": self._compute_privileged_critic(),
        }
        return obs, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        tr = self.active_track
        p = self.p_cfg
        cmd_steer = float(np.clip(action[0], -1.0, 1.0))
        cmd_long = float(np.clip(action[1], -1.0, 1.0))

        prev_s = self.s_m
        prev_prog = self.total_progress_m

        (
            self.x,
            self.y,
            self.psi,
            self.vx,
            self.vy,
            self.yaw_rate,
            self.steer_angle,
            self.long_act,
            self.ax,
            self.ay,
            self.gear,
        ) = step_f1_physics_numba(
            self.x,
            self.y,
            self.psi,
            self.vx,
            self.vy,
            self.yaw_rate,
            self.steer_angle,
            self.long_act,
            cmd_steer,
            cmd_long,
            p.dt,
            p.substeps,
            p.mass_kg,
            p.yaw_inertia,
            p.lf_m,
            p.lr_m,
            p.max_power_w,
            p.max_speed_mps,
            p.min_speed_mps,
            p.air_density,
            p.cl_a,
            p.cd_a,
            p.rolling_resist_n,
            p.mu_lat_base * self.grip_scale,
            p.mu_long_drive * self.grip_scale,
            p.mu_long_brake * self.grip_scale,
            p.cornering_stiffness_f,
            p.cornering_stiffness_r,
            p.max_steer_rad,
            p.steer_tau_s,
            p.long_tau_s,
        )

        (
            self.cur_idx,
            self.s_m,
            self.ey,
            self.d_left,
            self.d_right,
            self.psi_center,
        ) = tr.project(self.x, self.y, self.cur_idx)

        # Signed arc-length advance handling wrap-around at s = L -> 0
        ds_step = self.s_m - prev_s
        half_len = 0.5 * tr.length_m
        if ds_step < -half_len:
            ds_step += tr.length_m
        elif ds_step > half_len:
            ds_step -= tr.length_m

        self.steps += 1
        prev_time_s = self.elapsed_time_s
        self.elapsed_time_s += p.dt
        self.total_progress_m += ds_step

        # Track sector split crossings when starting from s=0
        s1_end = float(tr.metadata["sector_1_end_s"])
        s2_end = float(tr.metadata["sector_2_end_s"])
        if self.sector_1_time_s is None and prev_prog < s1_end <= self.total_progress_m:
            frac = (s1_end - prev_prog) / max(ds_step, 1e-6)
            self.sector_1_time_s = prev_time_s + frac * p.dt
        if self.sector_2_time_s is None and prev_prog < s2_end <= self.total_progress_m:
            frac = (s2_end - prev_prog) / max(ds_step, 1e-6)
            self.sector_2_time_s = prev_time_s + frac * p.dt

        self.prev_ranges = self.cur_ranges
        self.cur_ranges = cast_lidar_rays_numba(
            self.x,
            self.y,
            self.psi,
            self.cur_idx,
            self.lidar.ray_angles_rad,
            self.lidar.max_range,
            tr.left_seg_x0,
            tr.left_seg_y0,
            tr.left_seg_x1,
            tr.left_seg_y1,
            tr.right_seg_x0,
            tr.right_seg_y0,
            tr.right_seg_x1,
            tr.right_seg_y1,
        )

        obs = build_sensor_obs_numba(
            self.cur_ranges,
            self.prev_ranges,
            self.lidar.ray_angles_rad,
            self.lidar.max_range,
            p.dt,
            self.vx,
            self.vy,
            self.yaw_rate,
            self.ax,
            self.ay,
            self.steer_angle,
            p.max_steer_rad,
            self.long_act,
        )

        # Check collision / off-track / wrong-way
        min_wall_dist = min(self.d_left, self.d_right)
        heading_cos = np.cos(self.psi - self.psi_center)
        crashed = (min_wall_dist < p.collision_margin_m) or (heading_cos < -0.15)

        target_dist = self.max_laps * tr.length_m
        lap_completed = (not crashed) and (self.total_progress_m >= target_dist)

        # Compute exact interpolated lap time on finish-line crossing
        exact_lap_time_s: Optional[float] = None
        if lap_completed and ds_step > 1e-5:
            frac_finish = (target_dist - prev_prog) / ds_step
            exact_lap_time_s = prev_time_s + float(np.clip(frac_finish, 0.0, 1.0)) * p.dt

        # Expert-referenced RL reward (used during training; obs remains strictly sensor-only)
        v_tot = float(np.hypot(self.vx, self.vy))
        v_exp = float(tr.expert_v_mean[self.cur_idx])
        v_best = float(tr.expert_v_best[self.cur_idx])
        lat_exp = float(tr.raceline_lat[self.cur_idx])

        r_prog = 0.55 * ds_step
        # Primary speed target is the RB19's own grip envelope at this station, not Verstappen's
        # race pace (which carries fuel mass, tyre management and lift-and-coast and is therefore
        # several percent slower than what the model can physically do).
        v_cap = float(self._grip_profile()[self.cur_idx])
        # 90% of the envelope is the usable target in corners: the tanh tyre curve and the
        # friction-circle derating under combined throttle/brake make the analytic cap
        # optimistic. Where the profile is drivetrain-limited (straights) there is no cornering
        # constraint at all, so the target is the full top speed and the policy is pushed to
        # hold full throttle instead of settling at a comfortable straight-line speed.
        if v_cap >= p.max_speed_mps - 0.5:
            v_ref = p.max_speed_mps
        else:
            v_ref = 0.90 * v_cap
        on_straight = bool(v_cap >= p.max_speed_mps - 0.5)
        if on_straight:
            # On straights the only constraint is power: push to full throttle via a time-loss term
            r_speed = 0.25 * float(v_tot - v_ref) * p.dt
        else:
            # In corners keep the telemetry-aware speed match (asym band) so the policy does not
            # overshoot the grip envelope and crash on an unseen track
            # Corner target is 92% of the expert pace: slightly conservative so the policy does not
            # carry straight-line momentum into a turn it cannot make on an unseen circuit.
            # Reward v2: corner target raised from 0.92x to 1.00x Verstappen's race pace (and a
            # wider band above it), so the agent is no longer paid to corner ~8% slower than him.
            # The grip envelope is still enforced by r_overspeed and the crash penalty below.
            v_target_c = 1.00 * v_exp
            v_err_s = v_tot - v_target_c
            sigma_v = 8.0 if v_err_s < 0.0 else 6.0
            r_speed = 0.36 * float(np.exp(-0.5 * (v_err_s / sigma_v) ** 2))
            r_speed += 0.08 * float(np.clip(v_err_s / 8.0, -1.0, 1.0))
        # Reward v2: copying Verstappen's speed trace and racing line is now only a weak hint
        # (was 0.08 and 0.20) so the agent is free to find its own faster line.
        r_telemetry = 0.02 * float(np.exp(-0.5 * ((v_tot - v_exp) / 12.0) ** 2))
        # Reward v4: in the approach/braking zone and through a corner the line matters a lot
        # (outside -> apex -> outside). With only the weak 0.05 hint the policy learned to brake
        # late on the inside and pivot at full lock against the outer wall (Yas Marina T16).
        in_corner_zone = bool(self._corner_zone()[self.cur_idx])
        line_err = (self.ey - lat_exp) / (3.0 if in_corner_zone else 3.5)
        r_line = (0.22 if in_corner_zone else 0.05) * float(np.exp(-0.5 * line_err * line_err))
        # Reward v4: being far too slow in a corner was capped at -0.08/step, so scrubbing speed
        # down to half of Verstappen's apex speed was almost free. Penalise the deficit linearly.
        r_underspeed = 0.0
        if in_corner_zone:
            r_underspeed = -0.03 * max(0.0, 0.85 * v_exp - v_tot)
        # Above the envelope the tyres cannot hold the car, so hold the limit rather than ignore it
        r_overspeed = -0.05 * max(0.0, v_tot - v_cap - 2.0)

        d_steer = cmd_steer - float(self.prev_action[0])
        d_long = cmd_long - float(self.prev_action[1])
        r_smooth = -0.06 * (d_steer * d_steer) - 0.03 * (d_long * d_long)
        # Serrated kerb proximity feedback starting at 2.25m from barrier
        r_margin = -1.20 * max(0.0, 2.25 - min_wall_dist) ** 2

        reward = float(
            r_prog
            + r_speed
            + r_telemetry
            + r_line
            + r_underspeed
            + r_overspeed
            + r_smooth
            + r_margin
        )

        if crashed:
            # Reward v2: crash penalty raised from 55 so that extra pace is only worth it when
            # the car stays on track (fast-but-crashing versions were winning the rollouts).
            reward -= 150.0
        elif lap_completed and exact_lap_time_s is not None:
            ratio = float(np.clip(tr.metadata["best_lap_s"] / max(exact_lap_time_s, 1.0), 0.5, 1.25))
            reward += 30.0 + 20.0 * ratio

        self.prev_action[0] = cmd_steer
        self.prev_action[1] = cmd_long

        terminated = bool(crashed or lap_completed)
        truncated = bool((not terminated) and (self.steps >= self.max_episode_steps))

        s3_time = None
        if exact_lap_time_s is not None and self.sector_2_time_s is not None:
            s3_time = exact_lap_time_s - self.sector_2_time_s
        s2_delta = None
        if self.sector_2_time_s is not None and self.sector_1_time_s is not None:
            s2_delta = self.sector_2_time_s - self.sector_1_time_s

        info = {
            "circuit_id": tr.circuit_id,
            "s_m": self.s_m,
            "total_progress_m": self.total_progress_m,
            "progress_ratio": float(self.total_progress_m / target_dist),
            "x": self.x,
            "y": self.y,
            "psi": self.psi,
            "speed_mps": v_tot,
            "speed_kmh": v_tot * 3.6,
            "vx": self.vx,
            "vy": self.vy,
            "ax": self.ax,
            "ay": self.ay,
            "gear": self.gear,
            "throttle": max(0.0, self.long_act),
            "brake": max(0.0, -self.long_act),
            "steer_rad": self.steer_angle,
            "ey_center_m": self.ey,
            "ey_raceline_err_m": float(self.ey - lat_exp),
            "d_left_m": self.d_left,
            "d_right_m": self.d_right,
            "crashed": crashed,
            "lap_completed": lap_completed,
            "lap_time_s": exact_lap_time_s,
            "sector_1_s": self.sector_1_time_s,
            "sector_2_s": s2_delta,
            "sector_3_s": s3_time,
            "expert_v_mean_mps": v_exp,
            "expert_v_best_mps": v_best,
            "privileged_critic": self._compute_privileged_critic(),
        }

        return obs, reward, terminated, truncated, info
