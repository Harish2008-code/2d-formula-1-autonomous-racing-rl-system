"""Process raw 2023 Verstappen telemetry into arc-length aligned splines, racing lines, and boundaries."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from f1_racing_rl.config import CIRCUITS_2023, PROCESSED_DATA_DIR, RAW_DATA_DIR, CircuitSpec


def _parse_iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _rotate_2d(x: np.ndarray, y: np.ndarray, deg: float) -> Tuple[np.ndarray, np.ndarray]:
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    return c * x - s * y, s * x + c * y


def _fit_periodic_xy_spline(
    x: np.ndarray, y: np.ndarray, num_samples: int, smooth_sigma_pts: float = 1.5
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit a smooth periodic curve parameterized uniformly by arc-length s in [0, L)."""
    # Ensure endpoints don't duplicate before periodic wrap
    if np.hypot(x[0] - x[-1], y[0] - y[-1]) < 1.0:
        x = x[:-1]
        y = y[:-1]

    x_sm = gaussian_filter1d(x, sigma=smooth_sigma_pts, mode="wrap")
    y_sm = gaussian_filter1d(y, sigma=smooth_sigma_pts, mode="wrap")

    # Close loop for CubicSpline(bc_type='periodic')
    x_cl = np.append(x_sm, x_sm[0])
    y_cl = np.append(y_sm, y_sm[0])
    ds = np.hypot(np.diff(x_cl), np.diff(y_cl))
    # Guard against any zero-step duplicate points
    valid = np.concatenate([[True], ds > 0.05])
    x_cl = x_cl[valid]
    y_cl = y_cl[valid]
    if np.hypot(x_cl[0] - x_cl[-1], y_cl[0] - y_cl[-1]) > 1e-6:
        x_cl = np.append(x_cl, x_cl[0])
        y_cl = np.append(y_cl, y_cl[0])
    else:
        x_cl[-1] = x_cl[0]
        y_cl[-1] = y_cl[0]

    s_raw = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x_cl), np.diff(y_cl)))])
    total_len = float(s_raw[-1])

    cs_x = CubicSpline(s_raw, x_cl, bc_type="periodic")
    cs_y = CubicSpline(s_raw, y_cl, bc_type="periodic")

    # Iterative arc-length re-parameterization for true uniform ds
    s_grid = np.linspace(0.0, total_len, num_samples, endpoint=False)
    px = cs_x(s_grid)
    py = cs_y(s_grid)
    px_cl = np.append(px, px[0])
    py_cl = np.append(py, py[0])
    s_true = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(px_cl), np.diff(py_cl)))])
    true_len = float(s_true[-1])

    cs_x2 = CubicSpline(s_true, px_cl, bc_type="periodic")
    cs_y2 = CubicSpline(s_true, py_cl, bc_type="periodic")

    s_uni = np.linspace(0.0, true_len, num_samples, endpoint=False)
    rx = cs_x2(s_uni)
    ry = cs_y2(s_uni)
    dx = cs_x2(s_uni, 1)
    dy = cs_y2(s_uni, 1)
    ddx = cs_x2(s_uni, 2)
    ddy = cs_y2(s_uni, 2)

    norm = np.maximum(np.hypot(dx, dy), 1e-8)
    tx = dx / norm
    ty = dy / norm
    heading = np.arctan2(ty, tx)
    curvature = (dx * ddy - dy * ddx) / np.maximum(norm ** 3, 1e-8)

    return s_uni, rx, ry, tx, ty, heading, curvature, true_len


def _project_lap_onto_reference(
    lap: Dict[str, Any],
    origin_x: float,
    origin_y: float,
    rot_deg: float,
    ref_s: np.ndarray,
    ref_x: np.ndarray,
    ref_y: np.ndarray,
    total_len: float,
) -> Dict[str, np.ndarray]:
    """Synchronize raw location + car_data in time and resample onto reference arc-length s."""
    start_dt = _parse_iso(lap["date_start"])
    dur_s = float(lap["lap_duration_s"])

    loc = sorted(lap["location"], key=lambda r: r["date"])
    car = sorted(lap["car_data"], key=lambda r: r["date"])

    t_loc = np.array([(_parse_iso(r["date"]) - start_dt).total_seconds() for r in loc], dtype=float)
    lx_raw = np.array([r["x"] for r in loc], dtype=float) / 10.0 - origin_x
    ly_raw = np.array([r["y"] for r in loc], dtype=float) / 10.0 - origin_y
    lx_raw, ly_raw = _rotate_2d(lx_raw, ly_raw, rot_deg)

    t_car = np.array([(_parse_iso(r["date"]) - start_dt).total_seconds() for r in car], dtype=float)
    spd_kmh = np.array([r["speed"] for r in car], dtype=float)
    thr_raw = np.clip(np.array([r["throttle"] for r in car], dtype=float), 0.0, 100.0) / 100.0
    brk_raw = np.clip(np.array([1.0 if r["brake"] > 0 else 0.0 for r in car], dtype=float), 0.0, 1.0)
    gear_raw = np.array([r["n_gear"] for r in car], dtype=float)
    rpm_raw = np.array([r["rpm"] for r in car], dtype=float)
    drs_raw = np.array([1.0 if (r.get("drs") or 0) >= 10 else 0.0 for r in car], dtype=float)

    # Deduplicate strictly monotonic timestamps
    _, idx_loc = np.unique(t_loc, return_index=True)
    t_loc, lx_raw, ly_raw = t_loc[idx_loc], lx_raw[idx_loc], ly_raw[idx_loc]
    _, idx_car = np.unique(t_car, return_index=True)
    t_car = t_car[idx_car]
    spd_kmh, thr_raw, brk_raw = spd_kmh[idx_car], thr_raw[idx_car], brk_raw[idx_car]
    gear_raw, rpm_raw, drs_raw = gear_raw[idx_car], rpm_raw[idx_car], drs_raw[idx_car]

    # Resample onto uniform 50 Hz lap time grid t in [0, dur_s] using smooth cubic spline for GPS (3.7 Hz)
    n_t = max(int(round(dur_s * 50.0)), 500)
    t_grid = np.linspace(0.0, dur_s, n_t)
    cs_tx = CubicSpline(t_loc, lx_raw, bc_type="natural")
    cs_ty = CubicSpline(t_loc, ly_raw, bc_type="natural")
    x_t = cs_tx(t_grid)
    y_t = cs_ty(t_grid)
    v_mps_t = np.interp(t_grid, t_car, spd_kmh) / 3.6
    thr_t = np.interp(t_grid, t_car, thr_raw)
    brk_t = np.interp(t_grid, t_car, brk_raw)
    gear_t = np.interp(t_grid, t_car, gear_raw)
    rpm_t = np.interp(t_grid, t_car, rpm_raw)
    drs_t = np.interp(t_grid, t_car, drs_raw)

    # Project sequential points monotonically along closed loop (handles Suzuka bridge cleanly!)
    num_ref = len(ref_s)
    ds_ref = total_len / num_ref
    # Find starting index near t=0
    d0 = np.hypot(ref_x - x_t[0], ref_y - y_t[0])
    cur_idx = int(np.argmin(d0))
    s_unwrapped = np.zeros(n_t, dtype=float)
    s_unwrapped[0] = ref_s[cur_idx]

    search_ahead = max(int(45.0 / ds_ref), 15)
    search_behind = max(int(8.0 / ds_ref), 4)

    for k in range(1, n_t):
        offsets = np.arange(-search_behind, search_ahead + 1)
        cand_idx = (cur_idx + offsets) % num_ref
        dists = np.hypot(ref_x[cand_idx] - x_t[k], ref_y[cand_idx] - y_t[k])
        best_local = int(offsets[int(np.argmin(dists))])
        # Enforce non-decreasing forward progression along race lap
        step_idx = max(0, best_local)
        cur_idx = (cur_idx + step_idx) % num_ref
        s_unwrapped[k] = s_unwrapped[k - 1] + step_idx * ds_ref

    # Normalize unwrapped progress to span [s_0, s_0 + total_len] and map onto periodic [0, total_len)
    span = s_unwrapped[-1] - s_unwrapped[0]
    if span > 0.5 * total_len:
        s_rel = (s_unwrapped - s_unwrapped[0]) * (total_len / span)
    else:
        s_rel = np.linspace(0.0, total_len, n_t)
    s_mod = (s_unwrapped[0] + s_rel) % total_len

    # Sort by s_mod with periodic padding to interpolate cleanly onto ref_s
    order = np.argsort(s_mod)
    s_sorted = s_mod[order]
    s_pad = np.concatenate([s_sorted - total_len, s_sorted, s_sorted + total_len])

    def _interp_periodic(arr: np.ndarray) -> np.ndarray:
        a_ord = arr[order]
        a_pad = np.concatenate([a_ord, a_ord, a_ord])
        return np.interp(ref_s, s_pad, a_pad)

    return {
        "x": _interp_periodic(x_t),
        "y": _interp_periodic(y_t),
        "speed_mps": _interp_periodic(v_mps_t),
        "throttle": _interp_periodic(thr_t),
        "brake": _interp_periodic(brk_t),
        "gear": _interp_periodic(gear_t),
        "rpm": _interp_periodic(rpm_t),
        "drs": _interp_periodic(drs_t),
    }


def process_circuit_telemetry(
    raw_payload: Dict[str, Any],
    ds_target_m: float = 2.0,
) -> Dict[str, Any]:
    """Build smooth racing line, asymmetric FIA track boundaries, and 5-lap expert profiles."""
    rot_deg = float(raw_payload["circuit_map"].get("rotation_deg") or 0.0)
    track_width_m = float(raw_payload["track_width_m"])

    # Use fastest lap #0 start/finish line + circuit centroid for clean local coordinates (meters)
    lap0 = raw_payload["fastest_5_laps"][0]
    loc0 = sorted(lap0["location"], key=lambda r: r["date"])
    t0_dt = _parse_iso(lap0["date_start"])
    dur0 = float(lap0["lap_duration_s"])
    ts0 = np.array([(_parse_iso(r["date"]) - t0_dt).total_seconds() for r in loc0])
    mask0 = (ts0 >= 0.0) & (ts0 <= dur0)
    x0_dm = np.array([r["x"] for r in loc0], dtype=float)[mask0] / 10.0
    y0_dm = np.array([r["y"] for r in loc0], dtype=float)[mask0] / 10.0

    origin_x = float(np.mean(x0_dm))
    origin_y = float(np.mean(y0_dm))
    x0_rot, y0_rot = _rotate_2d(x0_dm - origin_x, y0_dm - origin_y, rot_deg)

    approx_len = float(np.sum(np.hypot(np.diff(x0_rot), np.diff(y0_rot))))
    num_pts = int(round(max(approx_len, 2500.0) / ds_target_m))

    # Initial reference curve from Lap #1 fastest
    ref_s, ref_x, ref_y, _, _, _, _, ref_len = _fit_periodic_xy_spline(
        x0_rot, y0_rot, num_samples=num_pts, smooth_sigma_pts=1.2
    )

    # Project all 5 fastest laps onto ref_s
    aligned_laps: List[Dict[str, np.ndarray]] = []
    for lap in raw_payload["fastest_5_laps"]:
        aligned_laps.append(
            _project_lap_onto_reference(
                lap, origin_x, origin_y, rot_deg, ref_s, ref_x, ref_y, ref_len
            )
        )

    # Consensus expert racing line across the 5 fastest laps
    laps_x = np.stack([al["x"] for al in aligned_laps], axis=0)  # (5, N)
    laps_y = np.stack([al["y"] for al in aligned_laps], axis=0)  # (5, N)
    med_x = np.median(laps_x, axis=0)
    med_y = np.median(laps_y, axis=0)

    s_grid, race_x, race_y, race_tx, race_ty, race_psi, race_kappa, track_len = _fit_periodic_xy_spline(
        med_x, med_y, num_samples=num_pts, smooth_sigma_pts=5.5
    )
    ds = track_len / num_pts
    # Left normal to racing line: (-ty, tx)
    race_nx = -race_ty
    race_ny = race_tx

    # Construct realistic geometric Track Centerline distinct from Expert Racing Line:
    # At corner apexes (high local |kappa|), racing line hugs inside kerb -> centerline is shifted outward.
    # At corner entry/exit (flanking zones), racing line hugs outside kerb -> centerline is shifted inward.
    sigma_apex = max(16.0 / ds, 3.0)
    sigma_zone = max(88.0 / ds, 12.0)
    k_narrow = gaussian_filter1d(race_kappa, sigma=sigma_apex, mode="wrap")
    k_broad = gaussian_filter1d(race_kappa, sigma=sigma_zone, mode="wrap")
    delta_k = k_narrow - 0.80 * k_broad
    eta = 0.24 * track_width_m * np.tanh(220.0 * delta_k)

    raw_cx = race_x - eta * race_nx
    raw_cy = race_y - eta * race_ny
    center_s, center_x, center_y, center_tx, center_ty, center_psi, center_kappa, center_len = _fit_periodic_xy_spline(
        raw_cx, raw_cy, num_samples=num_pts, smooth_sigma_pts=3.5
    )
    center_nx = -center_ty
    center_ny = center_tx
    ds = center_len / num_pts

    # Re-project all 5 fastest laps directly onto the final geometric centerline stations
    # so every station index i is strictly cross-sectionally aligned (zero longitudinal drift!)
    aligned_laps = [
        _project_lap_onto_reference(
            lap, origin_x, origin_y, rot_deg, center_s, center_x, center_y, center_len
        )
        for lap in raw_payload["fastest_5_laps"]
    ]
    laps_x = np.stack([al["x"] for al in aligned_laps], axis=0)
    laps_y = np.stack([al["y"] for al in aligned_laps], axis=0)

    # Smooth consensus racing line parameterized at exact centerline stations i = 0..num_pts-1
    race_x = gaussian_filter1d(np.median(laps_x, axis=0), sigma=5.5, mode="wrap")
    race_y = gaussian_filter1d(np.median(laps_y, axis=0), sigma=5.5, mode="wrap")
    r_dx = (np.roll(race_x, -1) - np.roll(race_x, 1)) / (2.0 * ds)
    r_dy = (np.roll(race_y, -1) - np.roll(race_y, 1)) / (2.0 * ds)
    r_ddx = (np.roll(race_x, -1) - 2.0 * race_x + np.roll(race_x, 1)) / (ds * ds)
    r_ddy = (np.roll(race_y, -1) - 2.0 * race_y + np.roll(race_y, 1)) / (ds * ds)
    r_norm = np.maximum(np.hypot(r_dx, r_dy), 1e-8)
    race_psi = np.arctan2(r_dy, r_dx)
    race_kappa = (r_dx * r_ddy - r_dy * r_ddx) / np.maximum(r_norm ** 3, 1e-8)
    track_len = float(np.sum(np.hypot(np.roll(race_x, -1) - race_x, np.roll(race_y, -1) - race_y)))

    # Compute lateral offsets of racing line and all 5 Verstappen laps relative to geometric centerline
    raceline_lat = (race_x - center_x) * center_nx + (race_y - center_y) * center_ny
    laps_lat = (laps_x - center_x[None, :]) * center_nx[None, :] + (laps_y - center_y[None, :]) * center_ny[None, :]

    base_half_w = 0.5 * track_width_m
    # Ensure all 5 real Verstappen laps stay inside physical barriers with >= 2.5m kerb+car margin
    req_left = np.maximum(base_half_w, np.max(laps_lat, axis=0) + 2.50)
    req_right = np.maximum(base_half_w, np.max(-laps_lat, axis=0) + 2.50)

    w_left = gaussian_filter1d(req_left, sigma=max(10.0 / ds, 2.0), mode="wrap")
    w_right = gaussian_filter1d(req_right, sigma=max(10.0 / ds, 2.0), mode="wrap")
    w_left = np.maximum(w_left, np.max(laps_lat, axis=0) + 2.30)
    w_right = np.maximum(w_right, np.max(-laps_lat, axis=0) + 2.30)

    # Curvature safety clamp on inner boundary to prevent wall loop/cusp at tight hairpins (e.g. Monaco T6)
    pos_k = center_kappa > 1e-4
    neg_k = center_kappa < -1e-4
    max_inner_left = np.where(pos_k, 0.80 / np.maximum(center_kappa, 1e-4), 100.0)
    max_inner_right = np.where(neg_k, 0.80 / np.maximum(-center_kappa, 1e-4), 100.0)
    w_left = np.minimum(w_left, max_inner_left)
    w_right = np.minimum(w_right, max_inner_right)
    # Guarantee racing line always has realistic >= 2.45 m kerb+half-car margin to barrier
    w_left = np.maximum(w_left, raceline_lat + 3.65)
    w_right = np.maximum(w_right, -raceline_lat + 3.65)

    left_x = center_x + w_left * center_nx
    left_y = center_y + w_left * center_ny
    right_x = center_x - w_right * center_nx
    right_y = center_y - w_right * center_ny

    # Expert telemetry profiles across the 5 fastest laps
    laps_v = np.stack([al["speed_mps"] for al in aligned_laps], axis=0)
    laps_thr = np.stack([al["throttle"] for al in aligned_laps], axis=0)
    laps_brk = np.stack([al["brake"] for al in aligned_laps], axis=0)
    laps_gear = np.stack([al["gear"] for al in aligned_laps], axis=0)
    laps_rpm = np.stack([al["rpm"] for al in aligned_laps], axis=0)
    laps_drs = np.stack([al["drs"] for al in aligned_laps], axis=0)

    v_best = gaussian_filter1d(laps_v[0], sigma=1.5, mode="wrap")
    v_mean = gaussian_filter1d(np.mean(laps_v, axis=0), sigma=1.5, mode="wrap")
    v_std = np.std(laps_v, axis=0)
    v_min = np.min(laps_v, axis=0)
    v_max = np.max(laps_v, axis=0)

    # Longitudinal & lateral expert accelerations along racing line
    dv_ds = (np.roll(v_mean, -1) - np.roll(v_mean, 1)) / (2.0 * ds)
    expert_ax = v_mean * dv_ds
    expert_ay = (v_mean ** 2) * race_kappa

    # Compute sector boundary arc-lengths from fastest lap sector times
    dt_seg = ds / np.maximum(v_best, 5.0)
    cum_t = np.cumsum(dt_seg)
    scale_t = float(lap0["lap_duration_s"]) / float(cum_t[-1])
    cum_t *= scale_t
    s1_end_s = float(np.interp(float(lap0["sector_1_s"]), cum_t, center_s))
    s2_end_s = float(
        np.interp(float(lap0["sector_1_s"]) + float(lap0["sector_2_s"]), cum_t, center_s)
    )

    # Transform official corner coordinates
    corners_out = []
    for c in raw_payload["circuit_map"].get("corners", []):
        tp = c.get("trackPosition") or {}
        if "x" in tp and "y" in tp:
            cx_m = float(tp["x"]) / 10.0 - origin_x
            cy_m = float(tp["y"]) / 10.0 - origin_y
            cx_r, cy_r = _rotate_2d(np.array([cx_m]), np.array([cy_m]), rot_deg)
            corners_out.append(
                {
                    "number": int(c.get("number") or 0),
                    "x": float(cx_r[0]),
                    "y": float(cy_r[0]),
                }
            )

    lap_summaries = [
        {
            "lap_number": int(l["lap_number"]),
            "lap_duration_s": float(l["lap_duration_s"]),
            "sector_1_s": float(l["sector_1_s"]),
            "sector_2_s": float(l["sector_2_s"]),
            "sector_3_s": float(l["sector_3_s"]),
        }
        for l in raw_payload["fastest_5_laps"]
    ]

    return {
        "metadata": {
            "round_number": int(raw_payload["round_number"]),
            "circuit_id": raw_payload["circuit_id"],
            "gp_name": raw_payload["gp_name"],
            "circuit_name": raw_payload["circuit_name"],
            "country": raw_payload["country"],
            "official_length_m": float(raw_payload["official_length_m"]),
            "computed_length_m": float(center_len),
            "raceline_length_m": float(track_len),
            "track_width_m": track_width_m,
            "is_test": bool(raw_payload["is_test"]),
            "num_stations": num_pts,
            "ds_m": float(center_len / num_pts),
            "sector_1_end_s": s1_end_s,
            "sector_2_end_s": s2_end_s,
            "best_lap_s": float(lap_summaries[0]["lap_duration_s"]),
            "mean_top5_lap_s": float(np.mean([l["lap_duration_s"] for l in lap_summaries])),
            "std_top5_lap_s": float(np.std([l["lap_duration_s"] for l in lap_summaries])),
            "fastest_5_laps": lap_summaries,
            "corners": corners_out,
        },
        "arrays": {
            "s_m": np.linspace(0.0, center_len, num_pts, endpoint=False).astype(np.float32),
            "center_x": center_x.astype(np.float32),
            "center_y": center_y.astype(np.float32),
            "center_tx": center_tx.astype(np.float32),
            "center_ty": center_ty.astype(np.float32),
            "center_psi": center_psi.astype(np.float32),
            "center_kappa": center_kappa.astype(np.float32),
            "w_left": w_left.astype(np.float32),
            "w_right": w_right.astype(np.float32),
            "left_x": left_x.astype(np.float32),
            "left_y": left_y.astype(np.float32),
            "right_x": right_x.astype(np.float32),
            "right_y": right_y.astype(np.float32),
            "race_x": race_x.astype(np.float32),
            "race_y": race_y.astype(np.float32),
            "race_psi": race_psi.astype(np.float32),
            "race_kappa": race_kappa.astype(np.float32),
            "raceline_lat": raceline_lat.astype(np.float32),
            "expert_v_best": v_best.astype(np.float32),
            "expert_v_mean": v_mean.astype(np.float32),
            "expert_v_std": v_std.astype(np.float32),
            "expert_v_min": v_min.astype(np.float32),
            "expert_v_max": v_max.astype(np.float32),
            "expert_throttle": np.mean(laps_thr, axis=0).astype(np.float32),
            "expert_brake": np.mean(laps_brk, axis=0).astype(np.float32),
            "expert_gear": np.mean(laps_gear, axis=0).astype(np.float32),
            "expert_rpm": np.mean(laps_rpm, axis=0).astype(np.float32),
            "expert_drs": np.mean(laps_drs, axis=0).astype(np.float32),
            "expert_ax": expert_ax.astype(np.float32),
            "expert_ay": expert_ay.astype(np.float32),
            "laps_x": laps_x.astype(np.float32),
            "laps_y": laps_y.astype(np.float32),
            "laps_v": laps_v.astype(np.float32),
            "laps_throttle": laps_thr.astype(np.float32),
            "laps_brake": laps_brk.astype(np.float32),
        },
    }


def process_all_circuits(
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Process all 22 raw circuit telemetry files into compact .npz + metadata JSON."""
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict[str, Any]] = []

    for spec in CIRCUITS_2023:
        raw_path = Path(raw_dir) / f"{spec.round_number:02d}_{spec.circuit_id}.json"
        if not raw_path.exists():
            raise FileNotFoundError(f"Missing raw telemetry file: {raw_path}")
        with open(raw_path, "r", encoding="utf-8") as f:
            raw_payload = json.load(f)

        proc = process_circuit_telemetry(raw_payload)
        npz_path = processed_dir / f"{spec.round_number:02d}_{spec.circuit_id}.npz"
        meta_path = processed_dir / f"{spec.round_number:02d}_{spec.circuit_id}_meta.json"

        np.savez_compressed(npz_path, **proc["arrays"])
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(proc["metadata"], f, indent=2)

        meta = proc["metadata"]
        manifest.append(meta)
        if verbose:
            split_lbl = "TEST" if meta["is_test"] else "TRAIN"
            print(
                f"[R{meta['round_number']:02d}] {split_lbl:5s} | {meta['circuit_id']:12s} | "
                f"len={meta['computed_length_m']:6.1f}m (FIA {meta['official_length_m']:6.1f}m) | "
                f"best={meta['best_lap_s']:.3f}s | mean5={meta['mean_top5_lap_s']:.3f}s | "
                f"vmax={float(np.max(proc['arrays']['expert_v_best']) * 3.6):.1f} km/h"
            )

    with open(processed_dir / "season_2023_manifest.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "season": 2023,
                "driver": "Max Verstappen (#1)",
                "total_circuits": len(manifest),
                "train_circuits": sum(1 for m in manifest if not m["is_test"]),
                "test_circuits": sum(1 for m in manifest if m["is_test"]),
                "total_expert_laps": sum(len(m["fastest_5_laps"]) for m in manifest),
                "held_out_test_circuit": "yas_marina",
                "circuits": manifest,
            },
            f,
            indent=2,
        )

    return manifest
