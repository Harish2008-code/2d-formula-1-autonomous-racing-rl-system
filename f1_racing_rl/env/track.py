"""2D Formula 1 circuit geometry, boundaries, expert racing line (hidden from agent), and projection."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import numba as nb
import numpy as np


@nb.njit(cache=True, fastmath=True)
def project_point_local_numba(
    x: float,
    y: float,
    prev_idx: int,
    center_x: np.ndarray,
    center_y: np.ndarray,
    center_tx: np.ndarray,
    center_ty: np.ndarray,
    w_left: np.ndarray,
    w_right: np.ndarray,
    ds: float,
    total_len: float,
) -> Tuple[int, float, float, float, float, float]:
    """
    Project world (x, y) onto track centerline around prev_idx.
    Returns: (best_idx, s_m, ey_center, d_left_wall, d_right_wall, psi_center)
    """
    n = center_x.shape[0]
    best_idx = 0
    min_d2 = 1e18

    if prev_idx < 0:
        for i in range(n):
            dx = x - center_x[i]
            dy = y - center_y[i]
            d2 = dx * dx + dy * dy
            if d2 < min_d2:
                min_d2 = d2
                best_idx = i
    else:
        for offset in range(-35, 56):
            i = (prev_idx + offset) % n
            dx = x - center_x[i]
            dy = y - center_y[i]
            d2 = dx * dx + dy * dy
            if d2 < min_d2:
                min_d2 = d2
                best_idx = i

    tx = center_tx[best_idx]
    ty = center_ty[best_idx]
    nx = -ty
    ny = tx

    dx = x - center_x[best_idx]
    dy = y - center_y[best_idx]
    along = dx * tx + dy * ty
    ey = dx * nx + dy * ny

    s_m = (best_idx * ds + along) % total_len

    # Linearly interpolate wall widths along fractional station
    frac = along / ds
    if frac >= 0.0:
        f = min(frac, 1.0)
        nxt = (best_idx + 1) % n
        wl = (1.0 - f) * w_left[best_idx] + f * w_left[nxt]
        wr = (1.0 - f) * w_right[best_idx] + f * w_right[nxt]
    else:
        f = min(-frac, 1.0)
        prv = (best_idx - 1 + n) % n
        wl = (1.0 - f) * w_left[best_idx] + f * w_left[prv]
        wr = (1.0 - f) * w_right[best_idx] + f * w_right[prv]

    d_left = wl - ey
    d_right = wr + ey
    psi_c = np.arctan2(ty, tx)

    return best_idx, s_m, ey, d_left, d_right, psi_c


@dataclass
class Track2D:
    """Complete 2D representation of a Formula 1 circuit with contiguous Numba-ready float64 arrays."""

    metadata: Dict[str, Any]
    s_m: np.ndarray
    center_x: np.ndarray
    center_y: np.ndarray
    center_tx: np.ndarray
    center_ty: np.ndarray
    center_psi: np.ndarray
    center_kappa: np.ndarray
    w_left: np.ndarray
    w_right: np.ndarray
    left_x: np.ndarray
    left_y: np.ndarray
    right_x: np.ndarray
    right_y: np.ndarray

    # Precomputed boundary wall segments (x0, y0, x1, y1) for fast LiDAR raycasting
    left_seg_x0: np.ndarray
    left_seg_y0: np.ndarray
    left_seg_x1: np.ndarray
    left_seg_y1: np.ndarray
    right_seg_x0: np.ndarray
    right_seg_y0: np.ndarray
    right_seg_x1: np.ndarray
    right_seg_y1: np.ndarray

    # Expert reference profiles (USED ONLY FOR REWARD/CRITIC/EVALUATION — NEVER EXPOSED TO AGENT OBS)
    race_x: np.ndarray
    race_y: np.ndarray
    race_psi: np.ndarray
    race_kappa: np.ndarray
    raceline_lat: np.ndarray
    expert_v_best: np.ndarray
    expert_v_mean: np.ndarray
    expert_v_std: np.ndarray
    expert_v_min: np.ndarray
    expert_v_max: np.ndarray
    expert_throttle: np.ndarray
    expert_brake: np.ndarray
    expert_gear: np.ndarray
    expert_ax: np.ndarray
    expert_ay: np.ndarray
    laps_x: np.ndarray
    laps_y: np.ndarray
    laps_v: np.ndarray
    laps_throttle: np.ndarray
    laps_brake: np.ndarray

    @property
    def circuit_id(self) -> str:
        return str(self.metadata["circuit_id"])

    @property
    def gp_name(self) -> str:
        return str(self.metadata["gp_name"])

    @property
    def circuit_name(self) -> str:
        return str(self.metadata["circuit_name"])

    @property
    def is_test(self) -> bool:
        return bool(self.metadata["is_test"])

    @property
    def length_m(self) -> float:
        return float(self.metadata["computed_length_m"])

    @property
    def ds_m(self) -> float:
        return float(self.metadata["ds_m"])

    @property
    def num_stations(self) -> int:
        return int(self.center_x.shape[0])

    @classmethod
    def from_processed_files(cls, npz_path: Path, meta_path: Path) -> "Track2D":
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        arr = np.load(npz_path)

        def f64(key: str) -> np.ndarray:
            return np.ascontiguousarray(arr[key], dtype=np.float64)

        lx = f64("left_x")
        ly = f64("left_y")
        rx = f64("right_x")
        ry = f64("right_y")

        lx_nxt = np.ascontiguousarray(np.roll(lx, -1))
        ly_nxt = np.ascontiguousarray(np.roll(ly, -1))
        rx_nxt = np.ascontiguousarray(np.roll(rx, -1))
        ry_nxt = np.ascontiguousarray(np.roll(ry, -1))

        return cls(
            metadata=meta,
            s_m=f64("s_m"),
            center_x=f64("center_x"),
            center_y=f64("center_y"),
            center_tx=f64("center_tx"),
            center_ty=f64("center_ty"),
            center_psi=f64("center_psi"),
            center_kappa=f64("center_kappa"),
            w_left=f64("w_left"),
            w_right=f64("w_right"),
            left_x=lx,
            left_y=ly,
            right_x=rx,
            right_y=ry,
            left_seg_x0=lx,
            left_seg_y0=ly,
            left_seg_x1=lx_nxt,
            left_seg_y1=ly_nxt,
            right_seg_x0=rx,
            right_seg_y0=ry,
            right_seg_x1=rx_nxt,
            right_seg_y1=ry_nxt,
            race_x=f64("race_x"),
            race_y=f64("race_y"),
            race_psi=f64("race_psi"),
            race_kappa=f64("race_kappa"),
            raceline_lat=f64("raceline_lat"),
            expert_v_best=f64("expert_v_best"),
            expert_v_mean=f64("expert_v_mean"),
            expert_v_std=f64("expert_v_std"),
            expert_v_min=f64("expert_v_min"),
            expert_v_max=f64("expert_v_max"),
            expert_throttle=f64("expert_throttle"),
            expert_brake=f64("expert_brake"),
            expert_gear=f64("expert_gear"),
            expert_ax=f64("expert_ax"),
            expert_ay=f64("expert_ay"),
            laps_x=f64("laps_x"),
            laps_y=f64("laps_y"),
            laps_v=f64("laps_v"),
            laps_throttle=f64("laps_throttle"),
            laps_brake=f64("laps_brake"),
        )

    def project(self, x: float, y: float, prev_idx: int = -1) -> Tuple[int, float, float, float, float, float]:
        return project_point_local_numba(
            x,
            y,
            prev_idx,
            self.center_x,
            self.center_y,
            self.center_tx,
            self.center_ty,
            self.w_left,
            self.w_right,
            self.ds_m,
            self.length_m,
        )
