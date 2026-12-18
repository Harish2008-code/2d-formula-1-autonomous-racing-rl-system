"""Numba-accelerated 2D Formula 1 dynamic single-track vehicle physics model (RB19 class)."""

from __future__ import annotations

from typing import Tuple

import numba as nb
import numpy as np

from f1_racing_rl.config import PhysicsConfig


@nb.njit(cache=True, fastmath=True)
def _clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@nb.njit(cache=True, fastmath=True)
def step_f1_physics_numba(
    x: float,
    y: float,
    psi: float,
    vx: float,
    vy: float,
    yaw_rate: float,
    steer_angle: float,
    long_act: float,
    cmd_steer: float,
    cmd_long: float,
    dt: float,
    substeps: int,
    mass: float,
    iz: float,
    lf: float,
    lr: float,
    max_power: float,
    max_speed: float,
    min_speed: float,
    rho: float,
    cl_a: float,
    cd_a: float,
    f_roll: float,
    mu_lat: float,
    mu_drive: float,
    mu_brake: float,
    cf: float,
    cr: float,
    max_steer: float,
    steer_tau: float,
    long_tau: float,
) -> Tuple[float, float, float, float, float, float, float, float, float, float, float]:
    """
    Advance 2D F1 dynamic-kinematic blended bicycle model by dt using `substeps` Euler-Heun steps.
    State: (x, y, psi, vx, vy, yaw_rate, steer_angle, long_act)
    Commands: cmd_steer in [-1, 1] (+left, -right), cmd_long in [-1, 1] (+throttle, -brake)
    Returns updated (x, y, psi, vx, vy, yaw_rate, steer_angle, long_act, ax_body, ay_body, gear)
    """
    h = dt / substeps
    g = 9.81
    l_wb = lf + lr
    cmd_s = _clamp(cmd_steer, -1.0, 1.0)
    cmd_l = _clamp(cmd_long, -1.0, 1.0)

    ax_out = 0.0
    ay_out = 0.0

    for _ in range(substeps):
        v_tot = np.hypot(vx, vy)
        # Aerodynamic downforce & drag
        q_dyn = 0.5 * rho * v_tot * v_tot
        f_down = q_dyn * cl_a
        f_drag = q_dyn * cd_a + f_roll

        fz_total = mass * g + f_down
        # Weight distribution (front ~46%, rear ~54% static + aero balance)
        fz_f = fz_total * (lr / l_wb)
        fz_r = fz_total * (lf / l_wb)

        # Speed-envelope steering rack limit + first-order servo actuator
        ay_cap = (mu_lat * fz_total) / mass
        steer_lim = min(max_steer, (l_wb * ay_cap) / max(v_tot * v_tot, 64.0) + 0.18)
        target_steer = cmd_s * steer_lim
        steer_angle += (target_steer - steer_angle) * min(1.0, h / max(steer_tau, h))
        long_act += (cmd_l - long_act) * min(1.0, h / max(long_tau, h))

        # Longitudinal tire forces (throttle vs carbon-carbon braking)
        if long_act >= 0.0:
            throttle = long_act
            f_eng = (max_power * throttle) / max(vx, 14.0)
            # F1 torque-map traction envelope preserves rear lateral stability while cornering
            corner_load = min(0.45, 1.2 * abs(steer_angle) + 0.12 * abs(yaw_rate))
            fx_drive_max = mu_drive * (1.0 - corner_load) * fz_r
            fx_r_cmd = min(f_eng, fx_drive_max)
            fx_f_cmd = 0.0
            if vx >= max_speed:
                fx_r_cmd = min(fx_r_cmd, f_drag)
        else:
            brake = -long_act
            f_brk_tot = brake * mu_brake * fz_total
            # 56% front / 44% rear brake bias
            fx_f_cmd = -0.56 * f_brk_tot
            fx_r_cmd = -0.44 * f_brk_tot
            if vx <= min_speed and (fx_f_cmd + fx_r_cmd) < 0.0:
                fx_f_cmd = 0.0
                fx_r_cmd = 0.0

        # Dynamic lateral tire forces (305mm front / 405mm wider rear Pirelli slick balance)
        vx_safe = max(vx, 6.0)
        alpha_f = steer_angle - np.arctan2(vy + lf * yaw_rate, vx_safe)
        alpha_r = -np.arctan2(vy - lr * yaw_rate, vx_safe)

        fy_f_max = (0.96 * mu_lat) * fz_f
        fy_r_max = (1.14 * mu_lat) * fz_r

        # Friction circle derating on lateral grip under heavy braking/acceleration
        fx_f_lim = max(mu_brake * fz_f, 1.0)
        fx_r_lim = max(max(mu_drive, mu_brake) * fz_r, 1.0)
        rem_f = np.sqrt(max(0.60, 1.0 - min(0.40, (fx_f_cmd / fx_f_lim) ** 2)))
        rem_r = np.sqrt(max(0.65, 1.0 - min(0.35, (fx_r_cmd / fx_r_lim) ** 2)))

        fy_f_cap = fy_f_max * rem_f
        fy_r_cap = fy_r_max * rem_r

        # Smooth saturating Pacejka-tanh tire curve (wider rear contact patch cr = 1.25 * cr)
        fy_f = fy_f_cap * np.tanh((cf * alpha_f) / max(fy_f_cap, 1.0))
        fy_r = fy_r_cap * np.tanh((1.22 * cr * alpha_r) / max(fy_r_cap, 1.0))

        # Dynamic single-track equations of motion in body frame
        cos_d = np.cos(steer_angle)
        sin_d = np.sin(steer_angle)

        sum_fx = fx_r_cmd + fx_f_cmd * cos_d - fy_f * sin_d - f_drag
        sum_fy = fy_r + fy_f * cos_d + fx_f_cmd * sin_d
        mz = lf * (fy_f * cos_d + fx_f_cmd * sin_d) - lr * fy_r - (220.0 + 0.40 * q_dyn) * yaw_rate

        dvx_dyn = sum_fx / mass + vy * yaw_rate
        dvy_dyn = sum_fy / mass - vx * yaw_rate
        dr_dyn = mz / iz

        # Kinematic model for low-speed numerical smoothness (blended over vx in [7, 15] m/s)
        beta_kin = np.arctan((lr / l_wb) * np.tan(steer_angle))
        vy_kin = vx * np.tan(beta_kin)
        r_kin = (vx / l_wb) * np.tan(steer_angle)
        dvx_kin = (fx_r_cmd + fx_f_cmd - f_drag) / mass

        blend = _clamp((vx - 7.0) / 8.0, 0.0, 1.0)

        vx_next = vx + h * (blend * dvx_dyn + (1.0 - blend) * dvx_kin)
        vx_next = _clamp(vx_next, min_speed, max_speed)

        vy_dyn_next = vy + h * dvy_dyn
        r_dyn_next = yaw_rate + h * dr_dyn

        vy_next = blend * vy_dyn_next + (1.0 - blend) * vy_kin
        # Slick tire slip envelope (~13.5 deg max lateral drift before heavy tire scrub)
        vy_next = _clamp(vy_next, -0.24 * vx_next, 0.24 * vx_next)
        r_next = blend * r_dyn_next + (1.0 - blend) * r_kin
        r_next = _clamp(r_next, -2.8, 2.8)

        # World-frame pose integration (midpoint heading)
        psi_mid = psi + 0.5 * h * (yaw_rate + r_next)
        cp = np.cos(psi_mid)
        sp = np.sin(psi_mid)
        vx_mid = 0.5 * (vx + vx_next)
        vy_mid = 0.5 * (vy + vy_next)

        x += h * (vx_mid * cp - vy_mid * sp)
        y += h * (vx_mid * sp + vy_mid * cp)
        psi += h * 0.5 * (yaw_rate + r_next)
        # Wrap psi to [-pi, pi]
        psi = (psi + np.pi) % (2.0 * np.pi) - np.pi

        ax_out = sum_fx / mass
        ay_out = sum_fy / mass

        vx = vx_next
        vy = vy_next
        yaw_rate = r_next

    # Realistic 8-speed F1 sequential gearbox mapping from speed
    spd_kmh = np.hypot(vx, vy) * 3.6
    if spd_kmh < 85.0:
        gear = 2.0 if spd_kmh >= 55.0 else 1.0
    elif spd_kmh < 120.0:
        gear = 3.0
    elif spd_kmh < 158.0:
        gear = 4.0
    elif spd_kmh < 196.0:
        gear = 5.0
    elif spd_kmh < 236.0:
        gear = 6.0
    elif spd_kmh < 278.0:
        gear = 7.0
    else:
        gear = 8.0

    return x, y, psi, vx, vy, yaw_rate, steer_angle, long_act, ax_out, ay_out, gear
