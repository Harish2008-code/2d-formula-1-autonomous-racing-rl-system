"""Numba-accelerated 2D multi-beam LiDAR sensor for observing track boundaries and surrounding geometry."""

from __future__ import annotations

from typing import Tuple

import numba as nb
import numpy as np

from f1_racing_rl.config import LidarConfig
from f1_racing_rl.env.track import Track2D


@nb.njit(cache=True, fastmath=True)
def cast_lidar_rays_numba(
    car_x: float,
    car_y: float,
    car_psi: float,
    cur_idx: int,
    ray_angles_rad: np.ndarray,
    max_range: float,
    left_x0: np.ndarray,
    left_y0: np.ndarray,
    left_x1: np.ndarray,
    left_y1: np.ndarray,
    right_x0: np.ndarray,
    right_y0: np.ndarray,
    right_x1: np.ndarray,
    right_y1: np.ndarray,
) -> np.ndarray:
    """
    Cast all LiDAR beams in the ego frame against active left & right track boundary segments.
    Handles bridge overpasses (e.g. Suzuka figure-8) cleanly via connected corridor horizon.
    """
    n_rays = ray_angles_rad.shape[0]
    n_segs = left_x0.shape[0]
    ranges = np.empty(n_rays, dtype=np.float64)
    ray_dx = np.empty(n_rays, dtype=np.float64)
    ray_dy = np.empty(n_rays, dtype=np.float64)

    for r in range(n_rays):
        ang = car_psi + ray_angles_rad[r]
        ray_dx[r] = np.cos(ang)
        ray_dy[r] = np.sin(ang)
        ranges[r] = max_range

    cull_r = max_range + 16.0
    # Connected road corridor [-50 stations (~100m behind), +165 stations (~330m ahead)]
    behind = min(50, n_segs // 2)
    ahead = min(165, n_segs - behind - 1)

    for offset in range(-behind, ahead + 1):
        i = (cur_idx + offset) % n_segs

        # 1. Left boundary segment
        px0 = left_x0[i]
        py0 = left_y0[i]
        dlx = px0 - car_x
        dly = py0 - car_y
        if abs(dlx) <= cull_r or abs(dly) <= cull_r:
            sx = left_x1[i] - px0
            sy = left_y1[i] - py0
            for r in range(n_rays):
                rdx = ray_dx[r]
                rdy = ray_dy[r]
                denom = rdx * sy - rdy * sx
                if abs(denom) > 1e-9:
                    t = (dlx * sy - dly * sx) / denom
                    if 0.0 < t < ranges[r]:
                        u = (dlx * rdy - dly * rdx) / denom
                        if -1e-4 <= u <= 1.0001:
                            ranges[r] = t

        # 2. Right boundary segment
        qx0 = right_x0[i]
        qy0 = right_y0[i]
        drx = qx0 - car_x
        dry = qy0 - car_y
        if abs(drx) <= cull_r or abs(dry) <= cull_r:
            sx = right_x1[i] - qx0
            sy = right_y1[i] - qy0
            for r in range(n_rays):
                rdx = ray_dx[r]
                rdy = ray_dy[r]
                denom = rdx * sy - rdy * sx
                if abs(denom) > 1e-9:
                    t = (drx * sy - dry * sx) / denom
                    if 0.0 < t < ranges[r]:
                        u = (drx * rdy - dry * rdx) / denom
                        if -1e-4 <= u <= 1.0001:
                            ranges[r] = t

    return ranges


@nb.njit(cache=True, fastmath=True)
def _clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@nb.njit(cache=True, fastmath=True)
def extract_lidar_geometry_features_numba(
    ranges: np.ndarray,
    ray_angles_rad: np.ndarray,
    max_range: float,
) -> Tuple[float, float, float]:
    """
    Compute purely LiDAR-derived surrounding geometry descriptors (NO map or racing-line data):
      1. open_angle_norm: weighted angle toward longest-range LiDAR beams in [-1, 1]
      2. side_balance: (d_left_90 - d_right_90) / (d_left_90 + d_right_90 + 1e-3) in [-1, 1]
         Note: positive angle (+90 deg) is car's LEFT in standard right-handed 2D coordinates!
      3. fwd_cone_min: min normalized distance across central forward rays [-7 deg, +7 deg]
    """
    n_rays = ranges.shape[0]
    w_sum = 1e-8
    ang_acc = 0.0
    fwd_min = max_range
    # Indices: ray_angles_deg = [-115, -90(1), ..., -7(8), -3(9), 0(10), +3(11), +7(12), ..., +90(19), +115]
    for r in range(n_rays):
        d = ranges[r]
        ang = ray_angles_rad[r]
        # Cube-weighted free-space centroid emphasizes open straight/exit direction
        w = (d / max_range) ** 3
        w_sum += w
        ang_acc += w * ang
        if abs(ang) <= 0.13:  # ~7.5 deg forward hazard cone
            if d < fwd_min:
                fwd_min = d

    open_angle_norm = _clamp((ang_acc / w_sum) / 1.2, -1.0, 1.0)
    d_right_90 = ranges[1]
    d_left_90 = ranges[n_rays - 2]
    side_balance = (d_left_90 - d_right_90) / (d_left_90 + d_right_90 + 1e-3)
    fwd_cone_min = fwd_min / max_range

    return open_angle_norm, side_balance, fwd_cone_min


class LidarSensor2D:
    """Object-oriented wrapper around Numba 2D LiDAR raycaster for visualization and Gym env."""

    def __init__(self, config: LidarConfig = LidarConfig()) -> None:
        self.config = config
        self.ray_angles_deg = np.array(config.ray_angles_deg, dtype=np.float64)
        self.ray_angles_rad = np.deg2rad(self.ray_angles_deg)
        self.max_range = float(config.max_range_m)

    def scan(
        self, track: Track2D, x: float, y: float, psi: float, cur_idx: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (ranges_m [num_rays], hit_points_xy [num_rays, 2])."""
        ranges = cast_lidar_rays_numba(
            x,
            y,
            psi,
            cur_idx,
            self.ray_angles_rad,
            self.max_range,
            track.left_seg_x0,
            track.left_seg_y0,
            track.left_seg_x1,
            track.left_seg_y1,
            track.right_seg_x0,
            track.right_seg_y0,
            track.right_seg_x1,
            track.right_seg_y1,
        )
        world_angles = psi + self.ray_angles_rad
        hits = np.column_stack(
            [x + ranges * np.cos(world_angles), y + ranges * np.sin(world_angles)]
        )
        return ranges, hits
