"""Compiled 13-state ascent kernel.

This is intentionally a reduced ascent model:

* rigid-body 6DOF translation + quaternion attitude
* time-varying mass and diagonal inertia
* axial thrust and Mach/Reynolds drag
* global CNalpha/CP lift and pitching/yawing moment
* gravity, wind, airbrakes, and phase-managed staging

It does not include RocketPy's full distributed control-surface model.
"""

from __future__ import annotations

import os

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover - tests still run without numba
    def njit(*args, **kwargs):
        if args and callable(args[0]) and len(args) == 1 and not kwargs:
            return args[0]

        def decorator(fn):
            return fn
        return decorator


# Numba's on-disk cache is not safe to initialize concurrently from several
# forked/spawned Monte Carlo workers.  Single-case paths keep the cache;
# ``run_monte_carlo`` disables it before starting workers.
_NUMBA_CACHE = os.environ.get(
    "RAMSTARS_NUMBA_CACHE", "1"
).lower() not in ("0", "false", "no", "off")


@njit(cache=_NUMBA_CACHE)
def _qrot(q0, q1, q2, q3, vx, vy, vz):
    # Rotate a body-frame vector into the earth frame.
    tx = 2.0 * (q2 * vz - q3 * vy)
    ty = 2.0 * (q3 * vx - q1 * vz)
    tz = 2.0 * (q1 * vy - q2 * vx)
    return (
        vx + q0 * tx + (q2 * tz - q3 * ty),
        vy + q0 * ty + (q3 * tx - q1 * tz),
        vz + q0 * tz + (q1 * ty - q2 * tx),
    )


@njit(cache=_NUMBA_CACHE)
def _qrot_inv(q0, q1, q2, q3, vx, vy, vz):
    # Rotate an earth-frame vector into the body frame.
    tx = 2.0 * (-q2 * vz + q3 * vy)
    ty = 2.0 * (-q3 * vx + q1 * vz)
    tz = 2.0 * (-q1 * vy + q2 * vx)
    return (
        vx + q0 * tx + (-q2 * tz + q3 * ty),
        vy + q0 * ty + (-q3 * tx + q1 * tz),
        vz + q0 * tz + (-q1 * ty + q2 * tx),
    )


@njit(cache=_NUMBA_CACHE)
def _interp(x, xp, fp):
    return np.interp(float(x), xp, fp)


@njit(cache=_NUMBA_CACHE)
def _table_value(mach, alpha_deg, mach_grid, alpha_grid, table):
    """Bilinear lookup in a (mach, alpha) coefficient table."""
    if table.shape[1] <= 1 or alpha_deg <= 0.0:
        return _interp(mach, mach_grid, table[:, 0])
    alpha = min(abs(alpha_deg), alpha_grid[-1])
    j = 1
    for k in range(1, alpha_grid.shape[0]):
        if alpha <= alpha_grid[k]:
            j = k
            break
        j = k
    if j <= 0:
        j = 1
    if j >= alpha_grid.shape[0]:
        return _interp(mach, mach_grid, table[:, -1])
    a0 = alpha_grid[j - 1]
    a1 = alpha_grid[j]
    w = (alpha - a0) / max(a1 - a0, 1e-12)
    low = _interp(mach, mach_grid, table[:, j - 1])
    high = _interp(mach, mach_grid, table[:, j])
    return (1.0 - w) * low + w * high


@njit(cache=_NUMBA_CACHE)
def _drag_surface_value(mach, log_reynolds, mach_grid, log_reynolds_grid, table):
    """Bilinear lookup in the reduced Mach x log(Reynolds) drag surface."""
    if table.shape[0] <= 1:
        return _interp(mach, mach_grid, table[0])
    log_re = min(
        max(log_reynolds, log_reynolds_grid[0]), log_reynolds_grid[-1]
    )
    j = 1
    for k in range(1, log_reynolds_grid.shape[0]):
        if log_re <= log_reynolds_grid[k]:
            j = k
            break
        j = k
    if j >= log_reynolds_grid.shape[0]:
        return _interp(mach, mach_grid, table[-1])
    r0 = log_reynolds_grid[j - 1]
    r1 = log_reynolds_grid[j]
    w = (log_re - r0) / max(r1 - r0, 1e-12)
    low = _interp(mach, mach_grid, table[j - 1])
    high = _interp(mach, mach_grid, table[j])
    return (1.0 - w) * low + w * high


@njit(cache=_NUMBA_CACHE)
def _trilinear(mach, alpha_deg, phi, mach_grid, alpha_grid, phi_grid, table):
    """Trilinear interpolation for the Hoult/vortex-lattice load tables."""
    m = min(max(mach, mach_grid[0]), mach_grid[-1])
    a = min(max(alpha_deg, alpha_grid[0]), alpha_grid[-1])
    p = phi % (2.0 * np.pi)
    p = min(max(p, phi_grid[0]), phi_grid[-1])
    im = 0
    for i in range(1, mach_grid.shape[0]):
        if m <= mach_grid[i]:
            im = i
            break
        im = i
    ia = 0
    for i in range(1, alpha_grid.shape[0]):
        if a <= alpha_grid[i]:
            ia = i
            break
        ia = i
    ip = 0
    for i in range(1, phi_grid.shape[0]):
        if p <= phi_grid[i]:
            ip = i
            break
        ip = i
    im0 = max(im - 1, 0)
    ia0 = max(ia - 1, 0)
    ip0 = max(ip - 1, 0)
    wm = (m - mach_grid[im0]) / max(mach_grid[im] - mach_grid[im0], 1e-12)
    wa = (a - alpha_grid[ia0]) / max(alpha_grid[ia] - alpha_grid[ia0], 1e-12)
    wp = (p - phi_grid[ip0]) / max(phi_grid[ip] - phi_grid[ip0], 1e-12)
    return (
        (1.0 - wm) * (1.0 - wa) * (1.0 - wp) * table[im0, ia0, ip0]
        + wm * (1.0 - wa) * (1.0 - wp) * table[im, ia0, ip0]
        + (1.0 - wm) * wa * (1.0 - wp) * table[im0, ia, ip0]
        + wm * wa * (1.0 - wp) * table[im, ia, ip0]
        + (1.0 - wm) * (1.0 - wa) * wp * table[im0, ia0, ip]
        + wm * (1.0 - wa) * wp * table[im, ia0, ip]
        + (1.0 - wm) * wa * wp * table[im0, ia, ip]
        + wm * wa * wp * table[im, ia, ip]
    )


@njit(cache=_NUMBA_CACHE)
def _fin_load_increment(
    vb_x, vb_y, vb_z, wx, wy, wz,
    speed, mach, alpha, qbar,
    reference_area_m2, reference_diameter_m,
    n_sets, nfins, start, cp_z, radial_cp, cant, params,
    clalpha, cos_phi, sin_phi, alpha_grid_deg,
    roll_force, damp_grid, roll_damp,
    harm_set, harm_n, harm_phase, harm_sin, harm_cos,
    hoult_set, hoult_mach_grid, hoult_alpha_grid_deg,
    hoult_phi_grid_rad, hoult_load,
    lattice_set, lattice_load,
    mach_grid,
):
    """Return fin-set force/moment increments in body axes.

    This is the compiled counterpart of ``attach_openrocket_fin_load_only``:
    OpenRocket roll forcing/damping, local-fin stall deltas, and the
    Price & Woods / body-vortex harmonic increments.
    """
    out_fx = 0.0
    out_fy = 0.0
    out_fz = 0.0
    out_mx = 0.0
    out_my = 0.0
    out_mz = 0.0
    if n_sets <= 0 or speed <= 1e-9:
        return out_fx, out_fy, out_fz, out_mx, out_my, out_mz

    stream_x = -vb_x
    stream_y = -vb_y
    stream_z = -vb_z
    rate_norm = abs(wz) / max(speed, 1e-9)

    for iset in range(n_sets):
        n_fin = int(nfins[iset])
        first = int(start[iset])

        # OpenRocket roll forcing and damping.
        force_coeff = _table_value(
            mach, np.degrees(alpha), mach_grid, alpha_grid_deg,
            roll_force[iset],
        )
        damping = _table_value(
            mach, min(rate_norm, damp_grid[-1]),
            mach_grid, damp_grid, roll_damp[iset],
        )
        if wz < 0.0:
            damping = -damping
        out_mz += (
            (force_coeff - damping)
            * qbar * reference_area_m2 * reference_diameter_m
        )

        # Price & Woods / body-vortex harmonic increments.
        if harm_set.shape[0] > 0:
            lateral = np.sqrt(stream_x * stream_x + stream_y * stream_y)
            alpha_h = np.degrees(
                np.arctan2(lateral, abs(stream_z) + 1e-9)
            )
            phi_h = np.arctan2(stream_y, stream_x)
            for ih in range(harm_set.shape[0]):
                if int(harm_set[ih]) != iset:
                    continue
                n_h = float(harm_n[ih])
                phase_h = harm_phase[ih]
                sin_full = np.sin(n_h * phi_h + phase_h)
                cos_full = np.cos(n_h * phi_h + phase_h)
                sin_half = np.sin(0.5 * n_h * phi_h + phase_h)
                cos_half = np.cos(0.5 * n_h * phi_h + phase_h)
                coeff = np.empty(6)
                for ik in range(6):
                    amp_sin = _table_value(
                        mach, alpha_h, mach_grid, alpha_grid_deg,
                        harm_sin[ih, ik],
                    )
                    amp_cos = _table_value(
                        mach, alpha_h, mach_grid, alpha_grid_deg,
                        harm_cos[ih, ik],
                    )
                    if ik in (1, 3, 5):
                        coeff[ik] = amp_sin * sin_full + amp_cos * cos_full
                    else:
                        coeff[ik] = amp_sin * sin_half + amp_cos * cos_half
                out_fx += qbar * reference_area_m2 * coeff[2]
                out_fy += qbar * reference_area_m2 * coeff[1]
                out_fz += qbar * reference_area_m2 * coeff[0]
                out_mx += qbar * reference_area_m2 * reference_diameter_m * coeff[5]
                out_my += qbar * reference_area_m2 * reference_diameter_m * coeff[4]
                out_mz += qbar * reference_area_m2 * reference_diameter_m * coeff[3]

        # Hoult forebody-vortex and no-fit vortex-lattice roll models.
        lateral_h = np.sqrt(stream_x * stream_x + stream_y * stream_y)
        alpha_h = np.degrees(
            np.arctan2(lateral_h, abs(stream_z) + 1e-9)
        )
        phi_h = np.arctan2(stream_y, stream_x)
        if hoult_set.shape[0] > 0:
            for ih in range(hoult_set.shape[0]):
                if int(hoult_set[ih]) != iset:
                    continue
                for ik in range(6):
                    value = _trilinear(
                        mach, alpha_h, phi_h,
                        hoult_mach_grid, hoult_alpha_grid_deg,
                        hoult_phi_grid_rad, hoult_load[ih, :, :, :, ik],
                    ) * qbar
                    if ik == 0:
                        out_fx += value
                    elif ik == 1:
                        out_fy += value
                    elif ik == 2:
                        out_fz += value
                    elif ik == 3:
                        out_mx += value
                    elif ik == 4:
                        out_my += value
                    else:
                        out_mz += value
        if lattice_set.shape[0] > 0:
            for il in range(lattice_set.shape[0]):
                if int(lattice_set[il]) != iset:
                    continue
                out_mz += _trilinear(
                    mach, alpha_h, phi_h,
                    hoult_mach_grid, hoult_alpha_grid_deg,
                    hoult_phi_grid_rad, lattice_load[il],
                ) * qbar

        if params[iset, 0] <= 0.0:
            continue

        stall_angle = max(params[iset, 1], 1e-4)
        sharpness = max(params[iset, 2], 1.0)
        post_fraction = params[iset, 3]
        cn_scale = max(params[iset, 4], 0.05)
        force_scale = params[iset, 5]
        delta_scale = params[iset, 6]
        vortex_coeff = params[iset, 7]
        vortex_phase = params[iset, 8]
        apply_side = params[iset, 9] > 0.5
        apply_pitch = params[iset, 10] > 0.5

        cla = max(_interp(mach, mach_grid, clalpha[iset]), 0.0)
        if cla <= 1e-12:
            continue
        cn_max = max(
            cla * np.sin(stall_angle) * cn_scale, 1e-9
        )
        sin_stall = max(np.sin(stall_angle), 1e-9)
        vx = stream_x
        vy = stream_y
        vz = stream_z
        radial = radial_cp[iset]
        cpz = cp_z[iset]
        cant_angle = cant[iset]

        force_nl_x = 0.0
        force_nl_y = 0.0
        force_nl_z = 0.0
        force_lin_x = 0.0
        force_lin_y = 0.0
        force_lin_z = 0.0
        moment_nl_x = 0.0
        moment_nl_y = 0.0
        moment_nl_z = 0.0
        moment_lin_x = 0.0
        moment_lin_y = 0.0
        moment_lin_z = 0.0

        for ifin in range(n_fin):
            k = first + ifin
            cphi = cos_phi[k]
            sphi = sin_phi[k]
            # e_n = (-sin(phi), cos(phi), 0)
            enx = -sphi
            eny = cphi
            # w x (radial * e_r)
            frx = -wz * radial * sphi
            fry = wz * radial * cphi
            frz = wx * radial * sphi - wy * radial * cphi
            vlocal_x = vx - frx
            vlocal_y = vy - fry
            vlocal_z = vz - frz
            u = vlocal_z
            normal = vlocal_x * enx + vlocal_y * eny
            normal += u * np.sin(cant_angle)
            alpha_local = np.arctan2(normal, abs(u) + 1e-9)
            alpha_abs = abs(alpha_local)
            stall_factor = 1.0 / (
                1.0 + (alpha_abs / stall_angle) ** sharpness
            )
            saturated = cn_max * np.tanh(
                cla * np.sin(alpha_abs) / cn_max
            )
            post = (
                post_fraction * cn_max
                * min(np.sin(alpha_abs) / sin_stall, 1.0)
            )
            cn = stall_factor * saturated + (1.0 - stall_factor) * post
            direction = 1.0 if normal >= 0.0 else -1.0
            scale_nl = qbar * reference_area_m2 * force_scale * cn * direction
            scale_lin = qbar * reference_area_m2 * force_scale * cla * alpha_local
            fnx = scale_nl * enx
            fny = scale_nl * eny
            flx = scale_lin * enx
            fly = scale_lin * eny

            rx = radial * cphi
            ry = radial * sphi
            rz = cpz
            force_nl_x += fnx
            force_nl_y += fny
            force_lin_x += flx
            force_lin_y += fly
            # cross(r, force): force has no axial component.
            moment_nl_x += ry * 0.0 - rz * fny
            moment_nl_y += rz * fnx - rx * 0.0
            moment_nl_z += rx * fny - ry * fnx
            moment_lin_x += ry * 0.0 - rz * fly
            moment_lin_y += rz * flx - rx * 0.0
            moment_lin_z += rx * fly - ry * flx

        delta_fx = (force_nl_x - force_lin_x) * delta_scale
        delta_fy = (force_nl_y - force_lin_y) * delta_scale
        delta_fz = (force_nl_z - force_lin_z) * delta_scale
        delta_mx = (moment_nl_x - moment_lin_x) * delta_scale
        delta_my = (moment_nl_y - moment_lin_y) * delta_scale
        delta_mz = (moment_nl_z - moment_lin_z) * delta_scale

        # Low-order forebody-vortex roll moment.
        lateral = np.sqrt(stream_x * stream_x + stream_y * stream_y)
        alpha_body = np.arctan2(lateral, abs(stream_z) + 1e-9)
        phi_body = np.arctan2(stream_y, stream_x)
        vortex = (
            vortex_coeff
            * np.sin(2.0 * alpha_body)
            * np.sin(n_fin * (phi_body - vortex_phase))
            * qbar * reference_area_m2 * reference_diameter_m
        )
        delta_mz += vortex

        if apply_side:
            out_fx += delta_fx
            out_fy += delta_fy
            out_fz += delta_fz
        if apply_pitch:
            out_mx += delta_mx
            out_my += delta_my
        out_mz += delta_mz

    return out_fx, out_fy, out_fz, out_mx, out_my, out_mz


@njit(cache=_NUMBA_CACHE)
def rhs(
    t,
    y,
    time_s,
    mass_kg,
    ixx,
    iyy,
    izz,
    dry_mass_kg,
    dry_ixx,
    dry_izz,
    motor_ixx,
    motor_izz,
    motor_ixx_dot,
    motor_izz_dot,
    propellant_mass,
    mass_flow_rate,
    jet_b,
    jet_c,
    nozzle_radius,
    thrust_n,
    burn_start_s,
    burn_out_s,
    reference_pressure_pa,
    nozzle_area_m2,
    z_grid_m,
    density_kg_m3,
    pressure_pa,
    sound_speed_m_s,
    gravity_m_s2,
    wind_x_m_s,
    wind_y_m_s,
    mach_grid,
    cna_per_rad,
    cp_from_nose_m,
    alpha_grid_deg,
    alpha_mach_grid,
    cna_grid,
    cp_grid,
    cd_power_on,
    cd_power_off,
    drag_mach_grid,
    drag_log_reynolds,
    cd_power_on_7d,
    cd_power_off_7d,
    reference_diameter_m,
    viscosity_kg_m_s,
    reference_area_m2,
    total_length_m,
    cdm_from_tail_m,
    airbrake_params,
    extra_drag_area_m2,
    fin_n_sets,
    fin_nfins,
    fin_start,
    fin_cp_z,
    fin_radial_cp,
    fin_cant,
    fin_params,
    fin_clalpha,
    fin_cos_phi,
    fin_sin_phi,
    fin_alpha_grid_deg,
    fin_roll_force,
    fin_damp_grid,
    fin_roll_damp,
    fin_harm_set,
    fin_harm_n,
    fin_harm_phase,
    fin_harm_sin,
    fin_harm_cos,
    fin_hoult_set,
    fin_hoult_mach_grid,
    fin_hoult_alpha_grid_deg,
    fin_hoult_phi_grid_rad,
    fin_hoult_load,
    fin_lattice_set,
    fin_lattice_load,
):
    x, yy, z, vx, vy, vz, q0, q1, q2, q3, wx, wy, wz = y

    mass = max(_interp(t, time_s, mass_kg), 1e-6)
    prop_mass = max(_interp(t, time_s, propellant_mass), 0.0)
    dry_mass = max(float(dry_mass_kg), 1e-6)
    mu = (
        prop_mass * dry_mass / max(prop_mass + dry_mass, 1e-9)
        if prop_mass > 0.0 else 0.0
    )
    motor_ixx_t = _interp(t, time_s, motor_ixx)
    motor_izz_t = _interp(t, time_s, motor_izz)
    motor_ixx_dot_t = _interp(t, time_s, motor_ixx_dot)
    motor_izz_dot_t = _interp(t, time_s, motor_izz_dot)
    mass_flow_t = _interp(t, time_s, mass_flow_rate)

    rho = max(_interp(z, z_grid_m, density_kg_m3), 0.0)
    pressure = _interp(z, z_grid_m, pressure_pa)
    sound = max(_interp(z, z_grid_m, sound_speed_m_s), 1.0)
    gravity = _interp(z, z_grid_m, gravity_m_s2)
    wind_x = _interp(z, z_grid_m, wind_x_m_s)
    wind_y = _interp(z, z_grid_m, wind_y_m_s)

    # Free-stream velocity in the body frame.
    rvx = vx - wind_x
    rvy = vy - wind_y
    rvz = vz
    vb_x, vb_y, vb_z = _qrot_inv(
        q0, q1, q2, q3, rvx, rvy, rvz
    )
    speed = np.sqrt(rvx * rvx + rvy * rvy + rvz * rvz)
    if speed > 1e-9:
        mach = speed / sound
        alpha = np.arccos(max(-1.0, min(1.0, vb_z / speed)))
    else:
        mach = 0.0
        alpha = 0.0

    # The available aero tables are defined through 20 degrees.  Do not let
    # a tumbling recovery phase feed an unbounded alpha into the lift term.
    alpha_aero = min(alpha, np.radians(20.0))
    cna = max(_table_value(
        mach, np.degrees(alpha_aero), alpha_mach_grid, alpha_grid_deg, cna_grid
    ), 0.0)
    powered = burn_start_s <= t <= burn_out_s
    # RocketPy's 7-D drag API receives alpha and beta from the body-frame
    # stream velocity.  The current RamSTARS drag functions vary only with
    # Mach and Reynolds number, so the compiled surface samples those two
    # axes while preserving the same 7-D call contract.
    viscosity = max(_interp(z, z_grid_m, viscosity_kg_m_s), 1e-12)
    reynolds = (
        rho * speed * reference_diameter_m / viscosity if speed > 0.0 else 0.0
    )
    log_reynolds = np.log10(max(reynolds, 1.0))
    if drag_log_reynolds.shape[0] > 1:
        cd = _drag_surface_value(
            mach, log_reynolds, drag_mach_grid, drag_log_reynolds,
            cd_power_on_7d if powered else cd_power_off_7d,
        )
    else:
        cd = _interp(
            mach, mach_grid, cd_power_on if powered else cd_power_off
        )
    qbar = 0.5 * rho * speed * speed

    # Airbrake feedback: predict ballistic apogee and deploy proportionally
    # to the remaining altitude error.  Parameters are:
    # [max_area, target_apogee_agl, gain, min_mach, launch_elevation]
    airbrake_area = 0.0
    if airbrake_params[0] > 0.0 and mach >= airbrake_params[3]:
        altitude_agl = z - airbrake_params[4]
        predicted_apogee = altitude_agl + max(vz, 0.0) ** 2 / (2.0 * gravity)
        error = airbrake_params[1] - predicted_apogee
        deployment = max(0.0, min(1.0, airbrake_params[2] * error))
        airbrake_area = airbrake_params[0] * deployment

    # RocketPy's synthetic aero surface uses the stream velocity, which is
    # opposite the rocket's relative velocity.
    sx = -vb_x
    sy = -vb_y
    lateral = np.sqrt(sx * sx + sy * sy)
    if lateral > 1e-12:
        lift = qbar * reference_area_m2 * cna * alpha_aero
        fx = lift * sx / lateral
        fy = lift * sy / lateral
    else:
        fx = 0.0
        fy = 0.0
    # Axial drag must oppose the axial air-relative motion.  During descent
    # the body can point nose-up while falling, so a hard-coded negative-Z
    # drag would accelerate the fall instead of slowing it.
    axial_sign = 1.0 if vb_z >= 0.0 else -1.0
    fz = -axial_sign * qbar * (
        reference_area_m2 * cd + extra_drag_area_m2 + airbrake_area
    )

    # Thrust and motor pressure correction.
    thrust = 0.0
    if burn_start_s <= t <= burn_out_s:
        thrust = _interp(t, time_s, thrust_n)
        if reference_pressure_pa > 0.0 and nozzle_area_m2 > 0.0:
            thrust += (reference_pressure_pa - pressure) * nozzle_area_m2
    fz += thrust

    # Pitching/yawing moment from the global CP relative to the CDM.
    cp_nose = _table_value(
        mach, np.degrees(alpha_aero), alpha_mach_grid, alpha_grid_deg, cp_grid
    )
    z_cdm = total_length_m - cp_nose - cdm_from_tail_m
    mx = -z_cdm * fy
    my = z_cdm * fx
    mz = 0.0

    # Fin-level increments: OpenRocket roll forcing/damping and nonlinear
    # per-fin stall forces/moments.
    fin_fx, fin_fy, fin_fz, fin_mx, fin_my, fin_mz = _fin_load_increment(
        vb_x, vb_y, vb_z, wx, wy, wz,
        speed, mach, alpha, qbar,
        reference_area_m2, reference_diameter_m,
        fin_n_sets, fin_nfins, fin_start, fin_cp_z, fin_radial_cp,
        fin_cant, fin_params, fin_clalpha, fin_cos_phi, fin_sin_phi,
        fin_alpha_grid_deg, fin_roll_force, fin_damp_grid,
        fin_roll_damp,
        fin_harm_set, fin_harm_n, fin_harm_phase,
        fin_harm_sin, fin_harm_cos,
        fin_hoult_set, fin_hoult_mach_grid,
        fin_hoult_alpha_grid_deg, fin_hoult_phi_grid_rad,
        fin_hoult_load, fin_lattice_set, fin_lattice_load,
        mach_grid,
    )
    fx += fin_fx
    fy += fin_fy
    fz += fin_fz
    mx += fin_mx
    my += fin_my
    mz += fin_mz

    # RocketPy's rigid-body angular equations include the varying motor
    # inertia and the mass-flow jet-damping terms.
    b = jet_b
    c = jet_c
    denom_11 = max(
        dry_ixx + motor_ixx_t + mu * b * b, 1e-9
    )
    denom_33 = max(dry_izz + motor_izz_t, 1e-9)
    common_rate = (
        motor_ixx_dot_t
        + mass_flow_t * (dry_mass - 1.0) * (b / mass) ** 2
        - mass_flow_t * (
            (nozzle_radius / 2.0) ** 2
            + (c - b * mu / dry_mass) ** 2
        )
    )
    alpha1_dot = (
        mx - (
            wy * wz * (
                dry_izz + motor_izz_t
                - dry_ixx - motor_ixx_t - mu * b * b
            )
            + wx * common_rate
        )
    ) / denom_11
    alpha2_dot = (
        my - (
            wx * wz * (
                dry_ixx + motor_ixx_t + mu * b * b
                - dry_izz - motor_izz_t
            )
            + wy * common_rate
        )
    ) / denom_11
    alpha3_dot = (
        mz - wz * (
            motor_izz_dot_t - mass_flow_t * nozzle_radius * nozzle_radius / 2.0
        )
    ) / denom_33

    # RocketPy's mass-flow coupling in the body-frame linear acceleration.
    lx = (
        fx - b * prop_mass * (wy * wy + wz * wz)
        - 2.0 * c * mass_flow_t * wy
    ) / mass
    ly = (
        fy + b * prop_mass * (alpha3_dot + wx * wy)
        + 2.0 * c * mass_flow_t * wx
    ) / mass
    lz = (
        fz - b * prop_mass * (alpha2_dot - wx * wz)
    ) / mass
    fe_x, fe_y, fe_z = _qrot(q0, q1, q2, q3, lx, ly, lz)
    ax = fe_x
    ay = fe_y
    az = fe_z - gravity
    wx_dot = alpha1_dot
    wy_dot = alpha2_dot
    wz_dot = alpha3_dot

    # Quaternion derivative: q_dot = 0.5 * q * omega_body.
    q0_dot = 0.5 * (-wx * q1 - wy * q2 - wz * q3)
    q1_dot = 0.5 * (wx * q0 + wy * q3 - wz * q2)
    q2_dot = 0.5 * (wy * q0 + wz * q1 - wx * q3)
    q3_dot = 0.5 * (wz * q0 + wx * q2 - wy * q1)

    return np.array([
        vx, vy, vz, ax, ay, az,
        q0_dot, q1_dot, q2_dot, q3_dot,
        wx_dot, wy_dot, wz_dot,
    ])


@njit(cache=_NUMBA_CACHE)
def integrate_rk4(
    y0,
    time_end,
    dt,
    time_s,
    mass_kg,
    ixx,
    iyy,
    izz,
    dry_mass_kg,
    dry_ixx,
    dry_izz,
    motor_ixx,
    motor_izz,
    motor_ixx_dot,
    motor_izz_dot,
    propellant_mass,
    mass_flow_rate,
    jet_b,
    jet_c,
    nozzle_radius,
    thrust_n,
    burn_start_s,
    burn_out_s,
    reference_pressure_pa,
    nozzle_area_m2,
    z_grid_m,
    density_kg_m3,
    pressure_pa,
    sound_speed_m_s,
    gravity_m_s2,
    wind_x_m_s,
    wind_y_m_s,
    mach_grid,
    cna_per_rad,
    cp_from_nose_m,
    alpha_grid_deg,
    alpha_mach_grid,
    cna_grid,
    cp_grid,
    cd_power_on,
    cd_power_off,
    drag_mach_grid,
    drag_log_reynolds,
    cd_power_on_7d,
    cd_power_off_7d,
    reference_diameter_m,
    viscosity_kg_m_s,
    reference_area_m2,
    total_length_m,
    cdm_from_tail_m,
    airbrake_params,
    extra_drag_area_m2,
    fin_n_sets,
    fin_nfins,
    fin_start,
    fin_cp_z,
    fin_radial_cp,
    fin_cant,
    fin_params,
    fin_clalpha,
    fin_cos_phi,
    fin_sin_phi,
    fin_alpha_grid_deg,
    fin_roll_force,
    fin_damp_grid,
    fin_roll_damp,
    fin_harm_set,
    fin_harm_n,
    fin_harm_phase,
    fin_harm_sin,
    fin_harm_cos,
    fin_hoult_set,
    fin_hoult_mach_grid,
    fin_hoult_alpha_grid_deg,
    fin_hoult_phi_grid_rad,
    fin_hoult_load,
    fin_lattice_set,
    fin_lattice_load,
):
    n_steps = int(np.ceil(time_end / dt))
    times = np.empty(n_steps + 1)
    states = np.empty((n_steps + 1, 13))
    times[0] = 0.0
    states[0] = y0
    y = y0.copy()
    t = 0.0
    for i in range(n_steps):
        step = min(dt, time_end - t)
        if step <= 0.0:
            break
        k1 = rhs(
            t, y, time_s, mass_kg, ixx, iyy, izz,
            dry_mass_kg, dry_ixx, dry_izz,
            motor_ixx, motor_izz, motor_ixx_dot, motor_izz_dot,
            propellant_mass, mass_flow_rate, jet_b, jet_c, nozzle_radius,
            thrust_n,
            burn_start_s, burn_out_s, reference_pressure_pa,
            nozzle_area_m2, z_grid_m, density_kg_m3, pressure_pa,
            sound_speed_m_s, gravity_m_s2, wind_x_m_s, wind_y_m_s,
            mach_grid, cna_per_rad, cp_from_nose_m, alpha_grid_deg,
            alpha_mach_grid, cna_grid, cp_grid,
            cd_power_on, cd_power_off,
            drag_mach_grid, drag_log_reynolds,
            cd_power_on_7d, cd_power_off_7d,
            reference_diameter_m, viscosity_kg_m_s,
            reference_area_m2, total_length_m, cdm_from_tail_m,
            airbrake_params, extra_drag_area_m2,
            fin_n_sets, fin_nfins, fin_start, fin_cp_z,
            fin_radial_cp, fin_cant, fin_params, fin_clalpha,
            fin_cos_phi, fin_sin_phi, fin_alpha_grid_deg,
            fin_roll_force, fin_damp_grid, fin_roll_damp,
            fin_harm_set, fin_harm_n, fin_harm_phase,
            fin_harm_sin, fin_harm_cos,
            fin_hoult_set, fin_hoult_mach_grid,
            fin_hoult_alpha_grid_deg, fin_hoult_phi_grid_rad,
            fin_hoult_load, fin_lattice_set, fin_lattice_load,
        )
        k2 = rhs(
            t + 0.5 * step, y + 0.5 * step * k1, time_s, mass_kg,
            ixx, iyy, izz,
            dry_mass_kg, dry_ixx, dry_izz,
            motor_ixx, motor_izz, motor_ixx_dot, motor_izz_dot,
            propellant_mass, mass_flow_rate, jet_b, jet_c, nozzle_radius,
            thrust_n, burn_start_s, burn_out_s,
            reference_pressure_pa, nozzle_area_m2, z_grid_m,
            density_kg_m3, pressure_pa, sound_speed_m_s,
            gravity_m_s2, wind_x_m_s,
            wind_y_m_s, mach_grid, cna_per_rad, cp_from_nose_m,
            alpha_grid_deg, alpha_mach_grid, cna_grid, cp_grid,
            cd_power_on, cd_power_off,
            drag_mach_grid, drag_log_reynolds,
            cd_power_on_7d, cd_power_off_7d,
            reference_diameter_m, viscosity_kg_m_s,
            reference_area_m2, total_length_m,
            cdm_from_tail_m, airbrake_params,
            extra_drag_area_m2,
            fin_n_sets, fin_nfins, fin_start, fin_cp_z,
            fin_radial_cp, fin_cant, fin_params, fin_clalpha,
            fin_cos_phi, fin_sin_phi, fin_alpha_grid_deg,
            fin_roll_force, fin_damp_grid, fin_roll_damp,
            fin_harm_set, fin_harm_n, fin_harm_phase,
            fin_harm_sin, fin_harm_cos,
            fin_hoult_set, fin_hoult_mach_grid,
            fin_hoult_alpha_grid_deg, fin_hoult_phi_grid_rad,
            fin_hoult_load, fin_lattice_set, fin_lattice_load,
        )
        k3 = rhs(
            t + 0.5 * step, y + 0.5 * step * k2, time_s, mass_kg,
            ixx, iyy, izz,
            dry_mass_kg, dry_ixx, dry_izz,
            motor_ixx, motor_izz, motor_ixx_dot, motor_izz_dot,
            propellant_mass, mass_flow_rate, jet_b, jet_c, nozzle_radius,
            thrust_n, burn_start_s, burn_out_s,
            reference_pressure_pa, nozzle_area_m2, z_grid_m,
            density_kg_m3, pressure_pa, sound_speed_m_s,
            gravity_m_s2, wind_x_m_s,
            wind_y_m_s, mach_grid, cna_per_rad, cp_from_nose_m,
            alpha_grid_deg, alpha_mach_grid, cna_grid, cp_grid,
            cd_power_on, cd_power_off,
            drag_mach_grid, drag_log_reynolds,
            cd_power_on_7d, cd_power_off_7d,
            reference_diameter_m, viscosity_kg_m_s,
            reference_area_m2, total_length_m,
            cdm_from_tail_m, airbrake_params,
            extra_drag_area_m2,
            fin_n_sets, fin_nfins, fin_start, fin_cp_z,
            fin_radial_cp, fin_cant, fin_params, fin_clalpha,
            fin_cos_phi, fin_sin_phi, fin_alpha_grid_deg,
            fin_roll_force, fin_damp_grid, fin_roll_damp,
            fin_harm_set, fin_harm_n, fin_harm_phase,
            fin_harm_sin, fin_harm_cos,
            fin_hoult_set, fin_hoult_mach_grid,
            fin_hoult_alpha_grid_deg, fin_hoult_phi_grid_rad,
            fin_hoult_load, fin_lattice_set, fin_lattice_load,
        )
        k4 = rhs(
            t + step, y + step * k3, time_s, mass_kg,
            ixx, iyy, izz,
            dry_mass_kg, dry_ixx, dry_izz,
            motor_ixx, motor_izz, motor_ixx_dot, motor_izz_dot,
            propellant_mass, mass_flow_rate, jet_b, jet_c, nozzle_radius,
            thrust_n, burn_start_s, burn_out_s,
            reference_pressure_pa, nozzle_area_m2, z_grid_m,
            density_kg_m3, pressure_pa, sound_speed_m_s,
            gravity_m_s2, wind_x_m_s,
            wind_y_m_s, mach_grid, cna_per_rad, cp_from_nose_m,
            alpha_grid_deg, alpha_mach_grid, cna_grid, cp_grid,
            cd_power_on, cd_power_off,
            drag_mach_grid, drag_log_reynolds,
            cd_power_on_7d, cd_power_off_7d,
            reference_diameter_m, viscosity_kg_m_s,
            reference_area_m2, total_length_m,
            cdm_from_tail_m, airbrake_params,
            extra_drag_area_m2,
            fin_n_sets, fin_nfins, fin_start, fin_cp_z,
            fin_radial_cp, fin_cant, fin_params, fin_clalpha,
            fin_cos_phi, fin_sin_phi, fin_alpha_grid_deg,
            fin_roll_force, fin_damp_grid, fin_roll_damp,
            fin_harm_set, fin_harm_n, fin_harm_phase,
            fin_harm_sin, fin_harm_cos,
            fin_hoult_set, fin_hoult_mach_grid,
            fin_hoult_alpha_grid_deg, fin_hoult_phi_grid_rad,
            fin_hoult_load, fin_lattice_set, fin_lattice_load,
        )
        y = y + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        # Keep the quaternion normalized.
        qnorm = np.sqrt(y[6] * y[6] + y[7] * y[7] + y[8] * y[8] + y[9] * y[9])
        if qnorm > 0.0:
            y[6:10] /= qnorm
        t += step
        times[i + 1] = t
        states[i + 1] = y
    return times, states
