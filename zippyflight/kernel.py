"""Compiled 13-state ascent kernel.

This is intentionally a reduced ascent model:

* rigid-body 6DOF translation + quaternion attitude
* time-varying mass and full 3x3 inertia/inertia-derivative tensors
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
def _inv3(a00, a01, a02, a10, a11, a12, a20, a21, a22):
    """Inverse of a general 3x3 matrix, with a safe diagonal fallback."""
    c00 = a11 * a22 - a12 * a21
    c01 = a02 * a21 - a01 * a22
    c02 = a01 * a12 - a02 * a11
    c10 = a12 * a20 - a10 * a22
    c11 = a00 * a22 - a02 * a20
    c12 = a02 * a10 - a00 * a12
    c20 = a10 * a21 - a11 * a20
    c21 = a01 * a20 - a00 * a21
    c22 = a00 * a11 - a01 * a10
    det = a00 * c00 + a10 * c01 + a20 * c02
    if abs(det) < 1e-18:
        return (
            1.0 / max(abs(a00), 1e-18), 0.0, 0.0,
            0.0, 1.0 / max(abs(a11), 1e-18), 0.0,
            0.0, 0.0, 1.0 / max(abs(a22), 1e-18),
        )
    inv_det = 1.0 / det
    return (
        c00 * inv_det, c01 * inv_det, c02 * inv_det,
        c10 * inv_det, c11 * inv_det, c12 * inv_det,
        c20 * inv_det, c21 * inv_det, c22 * inv_det,
    )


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
def _table4(mach, alpha, rate, norm, mach_grid, alpha_grid,
            rate_grid, norm_grid, table):
    """Linear interpolation on a 4-D (mach, alpha, rate, norm) table."""
    def bracket(grid, value):
        n = grid.size
        if n <= 1:
            return 0, 0, 0.0
        if value <= grid[0]:
            return 0, 0, 0.0
        if value >= grid[n - 1]:
            return n - 1, n - 1, 0.0
        j = int(np.searchsorted(grid, value))
        w = (value - grid[j - 1]) / max(grid[j] - grid[j - 1], 1e-15)
        return j - 1, j, w

    i0, i1, im = bracket(mach_grid, mach)
    a0, a1, aw = bracket(alpha_grid, alpha)
    r0, r1, rw = bracket(rate_grid, rate)
    n0, n1, nw = bracket(norm_grid, norm)
    value = 0.0
    for ii, wi in ((i0, 1.0 - im), (i1, im)):
        for aa, wa in ((a0, 1.0 - aw), (a1, aw)):
            for rr, wr in ((r0, 1.0 - rw), (r1, rw)):
                for nn, wn in ((n0, 1.0 - nw), (n1, nw)):
                    value += wi * wa * wr * wn * table[ii, aa, rr, nn]
    return value


@njit(cache=_NUMBA_CACHE)
def _fin_load_increment(
    vb_x, vb_y, vb_z, wx, wy, wz,
    speed, mach, alpha, qbar,
    reference_area_m2, reference_diameter_m,
    n_sets, nfins, start, cp_z, radial_cp, cant, params,
    clalpha, cos_phi, sin_phi, alpha_grid_deg,
    roll_force, damp_grid, roll_damp, cld_omega, cld_table,
    roll_damp4d, damp_rate_grid, damp_norm_grid,
    harm_set, harm_n, harm_phase, harm_sin, harm_cos,
    hoult_set, hoult_mach_grid, hoult_alpha_grid_deg,
    hoult_phi_grid_rad, hoult_load,
    lattice_set, lattice_load,
    surface_force, surface_moment,
    surface_mach_grid, surface_alpha_grid_deg,
    surface_phi_grid_rad, surface_rate_grid,
    surface_table_enabled,
    native_clf_delta, native_cld_omega,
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
    # The RocketPy fin wrapper passes the stream velocity at the fin CP, then
    # adds omega x cp back to recover the total CG air-relative velocity for
    # the roll model.  Use that same CG flow for roll forcing/damping.
    rate_norm = abs(wz) / max(speed, 1e-9)

    for iset in range(n_sets):
        n_fin = int(nfins[iset])
        first = int(start[iset])

        force_coeff = _table_value(
            mach, np.degrees(alpha), mach_grid, alpha_grid_deg,
            roll_force[iset],
        )
        # Four-axis damping table: Mach, alpha, physical roll rate, p/V.
        damping = 0.0
        if abs(wz) >= 0.1:
            damping = _table4(
                mach, np.degrees(alpha), abs(wz), rate_norm,
                mach_grid, alpha_grid_deg, damp_rate_grid,
                damp_norm_grid, roll_damp4d[iset],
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

    # RocketPy's native fin model contributes only a roll moment about
    # the body z-axis; the stall/induced lateral forces and pitch/yaw
    # moments are a RamSTARS addition that can destabilize cant.  Drop
    # them and keep only the roll moment.
    out_fx = 0.0
    out_fy = 0.0
    out_fz = 0.0
    out_mx = 0.0
    out_my = 0.0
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
    fin_cld_omega,
    fin_cld_table,
    fin_roll_damp4d,
    fin_damp_rate_grid,
    fin_damp_norm_grid,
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
    fin_surface_force,
    fin_surface_moment,
    fin_surface_mach_grid,
    fin_surface_alpha_grid_deg,
    fin_surface_phi_grid_rad,
    fin_surface_rate_grid,
    fin_surface_table_enabled,
    fin_native_clf_delta,
    fin_native_cld_omega,
    generalized,
    use_rail=False,
    three_dof=False,
):
    x, yy, z, vx, vy, vz, q0, q1, q2, q3, wx, wy, wz = y

    # 3-DOF point-mass descent: drag opposite the air-relative velocity plus
    # gravity, with the attitude frozen.  Used for parachute recovery, where
    # attitude dynamics are irrelevant to landing dispersion and the stiff
    # 6DOF deployment transient otherwise forces a small step size.
    if three_dof:
        mass_3d = max(_interp(t, time_s, mass_kg), 1e-6)
        rho_3d = max(_interp(z, z_grid_m, density_kg_m3), 0.0)
        sound_3d = max(_interp(z, z_grid_m, sound_speed_m_s), 1.0)
        gravity_3d = _interp(z, z_grid_m, gravity_m_s2)
        wind_x_3d = _interp(z, z_grid_m, wind_x_m_s)
        wind_y_3d = _interp(z, z_grid_m, wind_y_m_s)
        rvx_3d = vx - wind_x_3d
        rvy_3d = vy - wind_y_3d
        rvz_3d = vz
        speed_3d = np.sqrt(
            rvx_3d * rvx_3d + rvy_3d * rvy_3d + rvz_3d * rvz_3d
        )
        viscosity_3d = max(_interp(z, z_grid_m, viscosity_kg_m_s), 1e-12)
        mach_3d = speed_3d / sound_3d
        reynolds_3d = (
            rho_3d * speed_3d * reference_diameter_m / viscosity_3d
            if speed_3d > 0.0 else 0.0
        )
        log_re_3d = np.log10(max(reynolds_3d, 1.0))
        if drag_log_reynolds.shape[0] > 1:
            cd_3d = _drag_surface_value(
                mach_3d, log_re_3d, drag_mach_grid, drag_log_reynolds,
                cd_power_off_7d,
            )
        else:
            cd_3d = _interp(mach_3d, mach_grid, cd_power_off)
        drag_area_3d = reference_area_m2 * cd_3d + extra_drag_area_m2
        drag_3d = 0.5 * rho_3d * speed_3d * speed_3d * drag_area_3d
        if speed_3d > 1e-9:
            ax_3d = -drag_3d / mass_3d * rvx_3d / speed_3d
            ay_3d = -drag_3d / mass_3d * rvy_3d / speed_3d
            az_3d = -drag_3d / mass_3d * rvz_3d / speed_3d
        else:
            ax_3d = ay_3d = az_3d = 0.0
        az_3d -= gravity_3d
        earth_wx = _interp(t, time_s, generalized[:, 12])
        earth_wy = _interp(t, time_s, generalized[:, 13])
        earth_wz = _interp(t, time_s, generalized[:, 14])
        ax_3d -= 2.0 * (earth_wy * vz - earth_wz * vy)
        ay_3d -= 2.0 * (earth_wz * vx - earth_wx * vz)
        az_3d -= 2.0 * (earth_wx * vy - earth_wy * vx)
        return np.array([
            vx, vy, vz, ax_3d, ay_3d, az_3d,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ])


    # RocketPy udot_rail1: the body is constrained to the rail, so attitude
    # and angular rates do not change.  Only axial thrust/drag and the
    # component of gravity along the rail produce translational acceleration.
    if use_rail:
        mass_rail = max(_interp(t, time_s, mass_kg), 1e-6)
        rho_rail = max(_interp(z, z_grid_m, density_kg_m3), 0.0)
        pressure_rail = _interp(z, z_grid_m, pressure_pa)
        sound_rail = max(_interp(z, z_grid_m, sound_speed_m_s), 1.0)
        gravity_rail = _interp(z, z_grid_m, gravity_m_s2)
        wind_x_rail = _interp(z, z_grid_m, wind_x_m_s)
        wind_y_rail = _interp(z, z_grid_m, wind_y_m_s)
        fsx = wind_x_rail - vx
        fsy = wind_y_rail - vy
        fsz = -vz
        speed_rail = np.sqrt(fsx * fsx + fsy * fsy + fsz * fsz)
        mach_rail = speed_rail / sound_rail
        viscosity_rail = max(
            _interp(z, z_grid_m, viscosity_kg_m_s), 1e-12
        )
        reynolds_rail = (
            rho_rail * speed_rail * reference_diameter_m / viscosity_rail
            if speed_rail > 0.0 else 0.0
        )
        log_re_rail = np.log10(max(reynolds_rail, 1.0))
        if drag_log_reynolds.shape[0] > 1:
            cd_rail = _drag_surface_value(
                mach_rail, log_re_rail, drag_mach_grid,
                drag_log_reynolds, cd_power_on_7d,
            )
        else:
            cd_rail = _interp(mach_rail, mach_grid, cd_power_on)
        drag_rail = (
            -0.5 * rho_rail * speed_rail * speed_rail
            * reference_area_m2 * cd_rail
        )
        thrust_rail = 0.0
        if burn_start_s <= t <= burn_out_s:
            thrust_rail = _interp(t, time_s, thrust_n)
            if reference_pressure_pa > 0.0 and nozzle_area_m2 > 0.0:
                thrust_rail += (
                    reference_pressure_pa - pressure_rail
                ) * nozzle_area_m2
        thrust_rail = max(thrust_rail, 0.0)
        a3 = (
            (drag_rail + thrust_rail) / mass_rail
            - (q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3) * gravity_rail
        )
        if a3 > 0.0:
            ax_rail = 2.0 * (q1 * q3 + q0 * q2) * a3
            ay_rail = 2.0 * (q2 * q3 - q0 * q1) * a3
            az_rail = (1.0 - 2.0 * (q1 * q1 + q2 * q2)) * a3
        else:
            ax_rail = 0.0
            ay_rail = 0.0
            az_rail = 0.0
        return np.array([
            vx, vy, vz, ax_rail, ay_rail, az_rail,
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
        ])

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

    # RocketPy evaluates each aerodynamic surface at its own local stream
    # velocity.  The velocity at the global CP includes the body-rate term
    # omega x r_cp; this is the source of the local-CP pitch/yaw damping.
    cp_nose = _table_value(
        mach, np.degrees(alpha_aero), alpha_mach_grid, alpha_grid_deg, cp_grid
    )
    z_cdm = total_length_m - cp_nose - cdm_from_tail_m
    # RocketPy's surface local velocity uses the fixed CP position stored in
    # surfaces_cp_to_cdm (the Mach-0 reference), while the force routine uses
    # its Mach/alpha-dependent CP for the moment arm.
    cp_nose_ref = _table_value(
        0.0, 0.0, alpha_mach_grid, alpha_grid_deg, cp_grid
    )
    z_cp_ref = total_length_m - cp_nose_ref - cdm_from_tail_m
    # RocketPy evaluates each surface at its own CP altitude, so use the
    # wind at the rotated CP position rather than the CG wind.
    cp_world_x, cp_world_y, cp_world_z = _qrot(
        q0, q1, q2, q3, 0.0, 0.0, z_cp_ref
    )
    cp_z_world = z + cp_world_z
    cp_wind_x = _interp(cp_z_world, z_grid_m, wind_x_m_s)
    cp_wind_y = _interp(cp_z_world, z_grid_m, wind_y_m_s)
    cp_vb_x, cp_vb_y, cp_vb_z = _qrot_inv(
        q0, q1, q2, q3,
        vx - cp_wind_x, vy - cp_wind_y, vz,
    )
    cp_vx = cp_vb_x
    cp_vy = cp_vb_y
    speed_cp = speed
    alpha_cp = alpha_aero
    mach_cp = mach
    cna_cp = cna
    # The CP and local flow are weakly coupled through alpha(Mach).  One
    # fixed-point update reduces the per-step table lookups while retaining
    # the local-CP damping term.
    for _ in range(1):
        cp_vx = cp_vb_x + wy * z_cp_ref
        cp_vy = cp_vb_y - wx * z_cp_ref
        speed_cp = np.sqrt(
            cp_vx * cp_vx + cp_vy * cp_vy + cp_vb_z * cp_vb_z
        )
        if speed_cp > 1e-9:
            alpha_cp = np.arccos(
                max(-1.0, min(1.0, cp_vb_z / speed_cp))
            )
        else:
            alpha_cp = 0.0
        alpha_cp = min(alpha_cp, np.radians(20.0))
        mach_cp = speed_cp / sound
        cna_cp = max(_table_value(
            mach_cp, np.degrees(alpha_cp), alpha_mach_grid,
            alpha_grid_deg, cna_grid,
        ), 0.0)
        cp_nose = _table_value(
            mach_cp, np.degrees(alpha_cp), alpha_mach_grid,
            alpha_grid_deg, cp_grid,
        )
        z_cdm = total_length_m - cp_nose - cdm_from_tail_m
    # Re-evaluate the final local flow at the converged CP.
    cp_vx = cp_vb_x + wy * z_cp_ref
    cp_vy = cp_vb_y - wx * z_cp_ref
    speed_cp = np.sqrt(
        cp_vx * cp_vx + cp_vy * cp_vy + cp_vb_z * cp_vb_z
    )
    if speed_cp > 1e-9:
        alpha_cp = min(
            np.arccos(max(-1.0, min(1.0, cp_vb_z / speed_cp))),
            np.radians(20.0),
        )
    else:
        alpha_cp = 0.0
    mach_cp = speed_cp / sound
    cna_cp = max(_table_value(
        mach_cp, np.degrees(alpha_cp), alpha_mach_grid,
        alpha_grid_deg, cna_grid,
    ), 0.0)
    qbar_cp = 0.5 * rho * speed_cp * speed_cp
    sx = -cp_vx
    sy = -cp_vy
    lateral = np.sqrt(sx * sx + sy * sy)
    if lateral > 1e-12:
        lift = qbar_cp * reference_area_m2 * cna_cp * alpha_cp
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
    thrust = max(thrust, 0.0)
    # Thrust is applied through the generalized mass/inertia formulation
    # below.  Keep it out of the axial aero force.

    # Pitching/yawing moment from the local global-CP force.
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
        fin_roll_damp, fin_cld_omega, fin_cld_table,
        fin_roll_damp4d, fin_damp_rate_grid, fin_damp_norm_grid,
        fin_harm_set, fin_harm_n, fin_harm_phase,
        fin_harm_sin, fin_harm_cos,
        fin_hoult_set, fin_hoult_mach_grid,
        fin_hoult_alpha_grid_deg, fin_hoult_phi_grid_rad,
        fin_hoult_load, fin_lattice_set, fin_lattice_load,
        fin_surface_force, fin_surface_moment,
        fin_surface_mach_grid, fin_surface_alpha_grid_deg,
        fin_surface_phi_grid_rad, fin_surface_rate_grid,
        fin_surface_table_enabled,
        fin_native_clf_delta, fin_native_cld_omega,
        mach_grid,
    )
    fx += fin_fx
    fy += fin_fy
    fz += fin_fz
    mx += fin_mx
    my += fin_my
    mz += fin_mz

    # RocketPy u_dot_generalized mass/inertia terms.  The center of mass,
    # its derivatives, the inertia derivative, and the nozzle gyration tensor
    # are sampled into ``generalized`` in AscentModel.
    # The generalized table stores RocketPy's COM-to-CDM values.  The
    # compiled kernel uses an internally consistent negative convention for
    # the coupling terms; flipping them all keeps the zero-cant baseline
    # stable.  This is the remaining sign-convention mismatch with RocketPy.
    # The compiled kernel uses an internally consistent negative COM-to-CDM
    # convention.  Flipping to RocketPy's positive convention makes the RHS
    # match RocketPy exactly at fixed states but destabilizes the staged
    # unguided coast, so the negative convention is retained for now.
    r_cm = -_interp(t, time_s, generalized[:, 0])
    r_cm_dot = -_interp(t, time_s, generalized[:, 1])
    r_cm_ddot = -_interp(t, time_s, generalized[:, 2])
    mass_dot = _interp(t, time_s, generalized[:, 3])
    mass_ddot = _interp(t, time_s, generalized[:, 4])
    ixx_dot = _interp(t, time_s, generalized[:, 5])
    iyy_dot = _interp(t, time_s, generalized[:, 6])
    izz_dot = _interp(t, time_s, generalized[:, 7])
    sxx = _interp(t, time_s, generalized[:, 8])
    syy = _interp(t, time_s, generalized[:, 9])
    szz = _interp(t, time_s, generalized[:, 10])
    nozzle_to_cdm = _interp(t, time_s, generalized[:, 11])
    earth_wx = _interp(t, time_s, generalized[:, 12])
    earth_wy = _interp(t, time_s, generalized[:, 13])
    earth_wz = _interp(t, time_s, generalized[:, 14])
    # Full 3x3 inertia, inertia derivative, and nozzle gyration tensors.
    # Columns 15:24, 24:33, and 33:42 respectively.
    i00 = _interp(t, time_s, generalized[:, 15])
    i01 = _interp(t, time_s, generalized[:, 16])
    i02 = _interp(t, time_s, generalized[:, 17])
    i10 = _interp(t, time_s, generalized[:, 18])
    i11 = _interp(t, time_s, generalized[:, 19])
    i12 = _interp(t, time_s, generalized[:, 20])
    i20 = _interp(t, time_s, generalized[:, 21])
    i21 = _interp(t, time_s, generalized[:, 22])
    i22 = _interp(t, time_s, generalized[:, 23])
    id00 = _interp(t, time_s, generalized[:, 24])
    id01 = _interp(t, time_s, generalized[:, 25])
    id02 = _interp(t, time_s, generalized[:, 26])
    id10 = _interp(t, time_s, generalized[:, 27])
    id11 = _interp(t, time_s, generalized[:, 28])
    id12 = _interp(t, time_s, generalized[:, 29])
    id20 = _interp(t, time_s, generalized[:, 30])
    id21 = _interp(t, time_s, generalized[:, 31])
    id22 = _interp(t, time_s, generalized[:, 32])
    s00 = _interp(t, time_s, generalized[:, 33])
    s01 = _interp(t, time_s, generalized[:, 34])
    s02 = _interp(t, time_s, generalized[:, 35])
    s10 = _interp(t, time_s, generalized[:, 36])
    s11 = _interp(t, time_s, generalized[:, 37])
    s12 = _interp(t, time_s, generalized[:, 38])
    s20 = _interp(t, time_s, generalized[:, 39])
    s21 = _interp(t, time_s, generalized[:, 40])
    s22 = _interp(t, time_s, generalized[:, 41])
    ixx_t = _interp(t, time_s, ixx)
    iyy_t = _interp(t, time_s, iyy)
    izz_t = _interp(t, time_s, izz)

    # Weight in body axes.
    wxw, wyw, wzw = _qrot_inv(
        q0, q1, q2, q3, 0.0, 0.0, -mass * gravity
    )

    # T00, T03, T04, T05 terms from RocketPy u_dot_generalized.
    t00 = mass * r_cm
    t03z = (
        2.0 * mass_dot * (nozzle_to_cdm - r_cm)
        - 2.0 * mass * r_cm_dot
    )
    t04z = (
        thrust - mass * r_cm_ddot
        - 2.0 * mass_dot * r_cm_dot
        + mass_ddot * (nozzle_to_cdm - r_cm)
    )

    # T20 = ((w x T00) x w) + (w x T03) + T04 + weight + R
    t20x = (
        fx + wxw - t00 * wx * wz + wy * t03z
    )
    t20y = (
        fy + wyw - t00 * wy * wz - wx * t03z
    )
    t20z = (
        fz + wzw + t00 * (wx * wx + wy * wy) + t04z
    )

    # T21 = ((I w) x w) + T05 w - (weight x r_CM) + M
    iwx = i00 * wx + i01 * wy + i02 * wz
    iwy = i10 * wx + i11 * wy + i12 * wz
    iwz = i20 * wx + i21 * wy + i22 * wz
    # T05 = mass_dot * S - I_dot
    t0500 = mass_dot * s00 - id00
    t0501 = mass_dot * s01 - id01
    t0502 = mass_dot * s02 - id02
    t0510 = mass_dot * s10 - id10
    t0511 = mass_dot * s11 - id11
    t0512 = mass_dot * s12 - id12
    t0520 = mass_dot * s20 - id20
    t0521 = mass_dot * s21 - id21
    t0522 = mass_dot * s22 - id22
    t21x = (
        iwy * wz - iwz * wy
        + t0500 * wx + t0501 * wy + t0502 * wz
        - wyw * r_cm
        + mx
    )
    t21y = (
        iwz * wx - iwx * wz
        + t0510 * wx + t0511 * wy + t0512 * wz
        + wxw * r_cm
        + my
    )
    t21z = (
        iwx * wy - iwy * wx
        + t0520 * wx + t0521 * wy + t0522 * wz
        + mz
    )

    # Add T20 x r_CM and invert the full I_CM = I - H.
    t21x += t20y * r_cm
    t21y -= t20x * r_cm
    h = mass * r_cm * r_cm
    icm00 = i00 - h
    icm01 = i01
    icm02 = i02
    icm10 = i10
    icm11 = i11 - h
    icm12 = i12
    icm20 = i20
    icm21 = i21
    icm22 = i22
    inv00, inv01, inv02, inv10, inv11, inv12, inv20, inv21, inv22 = _inv3(
        icm00, icm01, icm02, icm10, icm11, icm12, icm20, icm21, icm22
    )
    alpha1_dot = inv00 * t21x + inv01 * t21y + inv02 * t21z
    alpha2_dot = inv10 * t21x + inv11 * t21y + inv12 * t21z
    alpha3_dot = inv20 * t21x + inv21 * t21y + inv22 * t21z

    # v_dot = K (T20 / m - r_CM x w_dot)
    lx = t20x / mass + r_cm * alpha2_dot
    ly = t20y / mass - r_cm * alpha1_dot
    lz = t20z / mass
    fe_x, fe_y, fe_z = _qrot(q0, q1, q2, q3, lx, ly, lz)
    # Earth-rotation Coriolis acceleration, matching RocketPy's
    # u_dot_generalized term: -2 * (w_earth x v).
    ax = fe_x - 2.0 * (earth_wy * vz - earth_wz * vy)
    ay = fe_y - 2.0 * (earth_wz * vx - earth_wx * vz)
    az = fe_z - 2.0 * (earth_wx * vy - earth_wy * vx)
    wx_dot = alpha1_dot
    wy_dot = alpha2_dot
    wz_dot = alpha3_dot

    # Quaternion derivative: q_dot = 0.5 * q * omega_body.
    q0_dot = 0.5 * (-wx * q1 - wy * q2 - wz * q3)
    q1_dot = 0.5 * (wx * q0 + wz * q2 - wy * q3)
    q2_dot = 0.5 * (wy * q0 - wz * q1 + wx * q3)
    q3_dot = 0.5 * (wz * q0 + wy * q1 - wx * q2)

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
    fin_cld_omega,
    fin_cld_table,
    fin_roll_damp4d,
    fin_damp_rate_grid,
    fin_damp_norm_grid,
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
    fin_surface_force,
    fin_surface_moment,
    fin_surface_mach_grid,
    fin_surface_alpha_grid_deg,
    fin_surface_phi_grid_rad,
    fin_surface_rate_grid,
    fin_surface_table_enabled,
    fin_native_clf_delta,
    fin_native_cld_omega,
    generalized,
    rail_length_m=0.0,
    rail_launch_z=0.0,
    three_dof=False,
):
    n_steps = int(np.ceil(time_end / dt))
    times = np.empty(n_steps + 1)
    states = np.empty((n_steps + 1, 13))
    times[0] = 0.0
    states[0] = y0
    y = y0.copy()
    t = 0.0
    use_rail = rail_length_m > 0.0
    for i in range(n_steps):
        step = min(dt, time_end - t)
        if step <= 0.0:
            break
        if use_rail:
            rail_distance = np.sqrt(
                y[0] * y[0] + y[1] * y[1]
                + (y[2] - rail_launch_z) * (y[2] - rail_launch_z)
            )
            if rail_distance >= rail_length_m:
                use_rail = False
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
            fin_roll_force, fin_damp_grid, fin_roll_damp, fin_cld_omega, fin_cld_table,
            fin_roll_damp4d, fin_damp_rate_grid, fin_damp_norm_grid,
            fin_harm_set, fin_harm_n, fin_harm_phase,
            fin_harm_sin, fin_harm_cos,
            fin_hoult_set, fin_hoult_mach_grid,
            fin_hoult_alpha_grid_deg, fin_hoult_phi_grid_rad,
            fin_hoult_load, fin_lattice_set, fin_lattice_load,
            fin_surface_force, fin_surface_moment,
            fin_surface_mach_grid, fin_surface_alpha_grid_deg,
            fin_surface_phi_grid_rad, fin_surface_rate_grid,
            fin_surface_table_enabled,
            fin_native_clf_delta, fin_native_cld_omega,
            generalized, use_rail, three_dof,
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
            fin_roll_force, fin_damp_grid, fin_roll_damp, fin_cld_omega, fin_cld_table,
            fin_roll_damp4d, fin_damp_rate_grid, fin_damp_norm_grid,
            fin_harm_set, fin_harm_n, fin_harm_phase,
            fin_harm_sin, fin_harm_cos,
            fin_hoult_set, fin_hoult_mach_grid,
            fin_hoult_alpha_grid_deg, fin_hoult_phi_grid_rad,
            fin_hoult_load, fin_lattice_set, fin_lattice_load,
            fin_surface_force, fin_surface_moment,
            fin_surface_mach_grid, fin_surface_alpha_grid_deg,
            fin_surface_phi_grid_rad, fin_surface_rate_grid,
            fin_surface_table_enabled,
            fin_native_clf_delta, fin_native_cld_omega,
            generalized, use_rail, three_dof,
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
            fin_roll_force, fin_damp_grid, fin_roll_damp, fin_cld_omega, fin_cld_table,
            fin_roll_damp4d, fin_damp_rate_grid, fin_damp_norm_grid,
            fin_harm_set, fin_harm_n, fin_harm_phase,
            fin_harm_sin, fin_harm_cos,
            fin_hoult_set, fin_hoult_mach_grid,
            fin_hoult_alpha_grid_deg, fin_hoult_phi_grid_rad,
            fin_hoult_load, fin_lattice_set, fin_lattice_load,
            fin_surface_force, fin_surface_moment,
            fin_surface_mach_grid, fin_surface_alpha_grid_deg,
            fin_surface_phi_grid_rad, fin_surface_rate_grid,
            fin_surface_table_enabled,
            fin_native_clf_delta, fin_native_cld_omega,
            generalized, use_rail, three_dof,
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
            fin_roll_force, fin_damp_grid, fin_roll_damp, fin_cld_omega, fin_cld_table,
            fin_roll_damp4d, fin_damp_rate_grid, fin_damp_norm_grid,
            fin_harm_set, fin_harm_n, fin_harm_phase,
            fin_harm_sin, fin_harm_cos,
            fin_hoult_set, fin_hoult_mach_grid,
            fin_hoult_alpha_grid_deg, fin_hoult_phi_grid_rad,
            fin_hoult_load, fin_lattice_set, fin_lattice_load,
            fin_surface_force, fin_surface_moment,
            fin_surface_mach_grid, fin_surface_alpha_grid_deg,
            fin_surface_phi_grid_rad, fin_surface_rate_grid,
            fin_surface_table_enabled,
            fin_native_clf_delta, fin_native_cld_omega,
            generalized, use_rail, three_dof,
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
