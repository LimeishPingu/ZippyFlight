"""Compiled fin-set load tables and local-fin force/moment helpers.

The RocketPy path exposes fin-level increments through
``OpenRocketRollModel``.  This module extracts the geometry, roll tables,
and nonlinear fin-stall parameters needed by the Numba kernel.

The compiled kernel evaluates:

* OpenRocket fin roll forcing and damping
* per-fin local-angle stall force/moment increments
* the low-order forebody-vortex roll term
* Price & Woods and body-vortex harmonic force/moment increments

Hoult vortex and vortex-lattice roll models remain Python-only for now.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .induced_aero import evaluate_amplitude

_HARM_KEYS = ("CX", "CY", "CN", "Cl", "Cm", "Cn")


def _function_value(function, mach, fallback=0.0):
    if function is None:
        return float(fallback)
    try:
        return float(function(float(mach)))
    except Exception:
        try:
            return float(function.get_value_opt(float(mach)))
        except Exception:
            return float(fallback)


def _vec_component(vector, index):
    try:
        return float(vector[index])
    except Exception:
        try:
            return float((vector.x, vector.y, vector.z)[index])
        except Exception:
            return 0.0


def _build_surface_table(
    surface,
    cp,
    mach_grid,
    alpha_grid_deg,
    phi_grid,
    rate_grid,
    *,
    rho=1.2,
    sound_speed=340.0,
):
    """Sample one surface's exact force/moment routine onto a table.

    The returned tables are normalized by dynamic pressure and reference
    area/length so the compiled kernel only needs a table lookup and a scale.
    """
    cpv = np.array([
        _vec_component(cp, 0),
        _vec_component(cp, 1),
        _vec_component(cp, 2),
    ], dtype=float)
    ref_area = max(
        float(getattr(surface, "reference_area", 0.0) or 0.0), 1e-12
    )
    ref_length = max(
        float(getattr(surface, "reference_length", 0.0) or 0.0), 1e-12
    )
    force = np.zeros(
        (mach_grid.size, alpha_grid_deg.size, phi_grid.size,
         rate_grid.size, 3),
        dtype=float,
    )
    moment = np.zeros_like(force)
    for i, mach in enumerate(mach_grid):
        total_speed = max(float(mach), 0.02) * sound_speed
        for j, alpha_deg in enumerate(alpha_grid_deg):
            alpha = math.radians(float(alpha_deg))
            for k, phi in enumerate(phi_grid):
                lateral = math.sin(alpha)
                axial = math.cos(alpha)
                # ``phi`` is the clock angle of the local stream, matching
                # the runtime lookup built from -v_body.
                stream_direction = np.array([
                    lateral * math.cos(float(phi)),
                    lateral * math.sin(float(phi)),
                    axial,
                ], dtype=float)
                for l, rate_norm in enumerate(rate_grid):
                    omega = np.array(
                        [0.0, 0.0, float(rate_norm) * total_speed],
                        dtype=float,
                    )
                    body_velocity = -total_speed * stream_direction
                    stream = -(body_velocity + np.cross(omega, cpv))
                    stream_speed = float(np.linalg.norm(stream))
                    stream_mach = stream_speed / sound_speed
                    out = np.asarray(
                        surface.compute_forces_and_moments(
                            tuple(stream), stream_speed, stream_mach,
                            rho, cpv, omega,
                        ),
                        dtype=float,
                    )
                    if out.size < 6:
                        out = np.pad(out, (0, 6 - out.size))
                    q = 0.5 * rho * total_speed * total_speed
                    force[i, j, k, l] = out[:3] / (q * ref_area)
                    moment[i, j, k, l] = out[3:6] / (
                        q * ref_area * ref_length
                    )
    return force, moment


@dataclass
class FinLoadTables:
    """Flattened fin-set data consumed by the compiled kernel."""

    n_sets: int
    nfins: np.ndarray
    start: np.ndarray
    cp_z: np.ndarray
    radial_cp: np.ndarray
    cant: np.ndarray
    params: np.ndarray
    clalpha: np.ndarray
    cos_phi: np.ndarray
    sin_phi: np.ndarray
    alpha_grid_deg: np.ndarray
    roll_force: np.ndarray
    damp_grid: np.ndarray
    roll_damp: np.ndarray
    cld_omega: np.ndarray
    cld_table: np.ndarray
    roll_damp4d: np.ndarray
    damp_rate_grid: np.ndarray
    damp_norm_grid: np.ndarray
    harm_set: np.ndarray
    harm_n: np.ndarray
    harm_phase: np.ndarray
    harm_sin: np.ndarray
    harm_cos: np.ndarray
    hoult_set: np.ndarray
    hoult_mach_grid: np.ndarray
    hoult_alpha_grid_deg: np.ndarray
    hoult_phi_grid_rad: np.ndarray
    hoult_load: np.ndarray
    lattice_set: np.ndarray
    lattice_load: np.ndarray
    surface_force: np.ndarray | None = None
    surface_moment: np.ndarray | None = None
    surface_mach_grid: np.ndarray | None = None
    surface_alpha_grid_deg: np.ndarray | None = None
    surface_phi_grid_rad: np.ndarray | None = None
    surface_rate_grid: np.ndarray | None = None
    surface_table_enabled: np.ndarray | None = None
    native_clf_delta: np.ndarray | None = None
    native_cld_omega: np.ndarray | None = None

    @classmethod
    def empty(cls, mach_count=1):
        mach_count = max(int(mach_count), 1)
        return cls(
            n_sets=0,
            nfins=np.empty(0, dtype=int),
            start=np.empty(0, dtype=int),
            cp_z=np.empty(0),
            radial_cp=np.empty(0),
            cant=np.empty(0),
            params=np.empty((0, 11)),
            clalpha=np.empty((0, mach_count)),
            cos_phi=np.empty(0),
            sin_phi=np.empty(0),
            alpha_grid_deg=np.linspace(0.0, 20.0, 21),
            roll_force=np.empty((0, mach_count, 21)),
            damp_grid=np.array([0.0], dtype=float),
            roll_damp=np.empty((0, mach_count, 1)),
            cld_omega=np.empty(0),
            cld_table=np.empty((0, mach_count, 1)),
            roll_damp4d=np.empty((0, mach_count, 1, 1, 1)),
            damp_rate_grid=np.empty(0),
            damp_norm_grid=np.empty(0),
            harm_set=np.empty(0, dtype=int),
            harm_n=np.empty(0, dtype=int),
            harm_phase=np.empty(0),
            harm_sin=np.empty((0, len(_HARM_KEYS), mach_count, 21)),
            harm_cos=np.empty((0, len(_HARM_KEYS), mach_count, 21)),
            hoult_set=np.empty(0, dtype=int),
            hoult_mach_grid=np.linspace(0.05, 8.0, 25),
            hoult_alpha_grid_deg=np.linspace(0.0, 20.0, 11),
            hoult_phi_grid_rad=np.linspace(0.0, 2.0 * math.pi, 25),
            hoult_load=np.empty((0, 25, 11, 25, 6)),
            lattice_set=np.empty(0, dtype=int),
            lattice_load=np.empty((0, 25, 11, 25)),
            surface_force=np.empty((0, 1, 1, 1, 1, 3)),
            surface_moment=np.empty((0, 1, 1, 1, 1, 3)),
            surface_mach_grid=np.array([0.0], dtype=float),
            surface_alpha_grid_deg=np.array([0.0], dtype=float),
            surface_phi_grid_rad=np.array([0.0], dtype=float),
            surface_rate_grid=np.array([0.0], dtype=float),
            surface_table_enabled=np.empty(0, dtype=np.bool_),
            native_clf_delta=np.empty((0, 1)),
            native_cld_omega=np.empty((0, 1)),
        )

    def kernel_args(self):
        return (
            int(self.n_sets),
            self.nfins,
            self.start,
            self.cp_z,
            self.radial_cp,
            self.cant,
            self.params,
            self.clalpha,
            self.cos_phi,
            self.sin_phi,
            self.alpha_grid_deg,
            self.roll_force,
            self.damp_grid,
            self.roll_damp,
            self.cld_omega,
            self.cld_table,
            self.roll_damp4d,
            self.damp_rate_grid,
            self.damp_norm_grid,
            self.harm_set,
            self.harm_n,
            self.harm_phase,
            self.harm_sin,
            self.harm_cos,
            self.hoult_set,
            self.hoult_mach_grid,
            self.hoult_alpha_grid_deg,
            self.hoult_phi_grid_rad,
            self.hoult_load,
            self.lattice_set,
            self.lattice_load,
            self.surface_force,
            self.surface_moment,
            self.surface_mach_grid,
            self.surface_alpha_grid_deg,
            self.surface_phi_grid_rad,
            self.surface_rate_grid,
            self.surface_table_enabled,
            self.native_clf_delta,
            self.native_cld_omega,
        )


def build_fin_load_tables(rocket, mach_grid, n_damp=21):
    """Extract fin roll/stall data from a RocketPy rocket.

    Surfaces without an ``_openrocket_roll_model`` are skipped because the
    aero override replaces their native lift with the synthetic global
    surface.
    """
    mach_grid = np.asarray(mach_grid, dtype=float)
    alpha_grid = np.linspace(0.0, 20.0, 21)
    # Full per-surface coefficient tables.  The compiled kernel cannot call
    # RocketPy surface objects, so sample each fin surface's own
    # compute_forces_and_moments into a compact (mach, alpha, phi, p/V) grid.
    surface_mach_grid = np.unique(np.r_[
        np.linspace(0.05, min(8.0, float(mach_grid[-1])), 24),
        float(mach_grid[-1]),
    ])
    surface_alpha_grid = np.array(
        [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0],
        dtype=float,
    )
    surface_phi_grid = np.linspace(0.0, 2.0 * math.pi, 8)
    surface_rate_grid = np.array(
        [-2.0, -1.0, -0.5, -0.2, -0.1, -0.05, -0.02, -0.01, 0.0,
         0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0],
        dtype=float,
    )
    surface_forces = []
    surface_moments = []
    surface_table_enabled = []
    hoult_mach_grid = np.linspace(0.05, 8.0, 25)
    hoult_alpha_grid = np.linspace(0.0, 20.0, 11)
    hoult_phi_grid = np.linspace(0.0, 2.0 * math.pi, 25)
    # Normalized roll rate p/V.  The OpenRocket damping expressions are
    # homogeneous in this ratio, apart from the explicit deadband.
    damp_grid = np.array(
        [0.0, 0.0005, 0.001, 0.0015, 0.002, 0.003, 0.005,
         0.0075, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0],
        dtype=float,
    )[:max(int(n_damp), 2)]

    sets = []
    total_fins = 0
    harm_set = []
    harm_n = []
    harm_phase = []
    harm_sin = []
    harm_cos = []
    hoult_set = []
    hoult_loads = []
    lattice_set = []
    lattice_loads = []
    native_clf_deltas = []
    native_cld_omegas = []
    for surface, _position in rocket.aerodynamic_surfaces:
        roll_model = getattr(surface, "_openrocket_roll_model", None)
        if roll_model is None:
            continue
        stall = getattr(roll_model, "fin_stall", None)
        n_fins = max(
            int(
                getattr(
                    stall,
                    "n_fins",
                    roll_model.fin_props.get("fin_count", 4),
                )
                or 4
            ),
            1,
        )
        cp = rocket.surfaces_cp_to_cdm.get(surface)
        cp_z = _vec_component(cp, 2)
        radial = float(
            getattr(
                stall,
                "radial_cp",
                roll_model.body_radius + roll_model.mac_span,
            )
        )
        cant = float(
            getattr(
                roll_model,
                "cant_angle_rad",
                getattr(stall, "cant", 0.0),
            )
        )
        # RocketPy's native fin roll coefficients (clf_delta, cld_omega).
        native_clf = np.zeros_like(mach_grid)
        native_cld = np.zeros_like(mach_grid)
        try:
            _roll = surface.roll_parameters
            _clf, _cld, _cant_native = _roll
            native_clf = np.array([
                float(_clf.get_value_opt(float(m))) for m in mach_grid
            ])
            native_cld = np.array([
                float(_cld.get_value_opt(float(m))) for m in mach_grid
            ])
        except Exception:
            pass
        native_clf_deltas.append(native_clf)
        native_cld_omegas.append(native_cld)
        has_stall = 1.0 if stall is not None else 0.0
        stall_angle = float(getattr(stall, "stall_angle", math.radians(12.0)))
        stall_sharpness = float(getattr(stall, "stall_sharpness", 2.5))
        post = float(getattr(stall, "post_stall_fraction", 0.8))
        cn_scale = float(getattr(stall, "cn_max_scale", 1.0))
        force_scale = float(getattr(stall, "force_scale", 1.0))
        delta_scale = float(getattr(stall, "delta_scale", 1.0))
        vortex_coeff = float(getattr(stall, "vortex_roll_coefficient", 0.0))
        vortex_phase = float(getattr(stall, "vortex_phase", 0.0))
        side_force = float(
            getattr(roll_model, "stall_apply_side_force", True)
        )
        pitch_yaw = float(
            getattr(roll_model, "stall_apply_pitch_yaw", True)
        )

        cla_source = getattr(stall, "clalpha_single_fin", None)
        if cla_source is None:
            cla_source = getattr(roll_model, "finite_span_clalpha", None)
        clalpha = np.array([
            _function_value(
                cla_source,
                m,
                fallback=roll_model.cna1(float(m), 0.0),
            )
            for m in mach_grid
        ])

        roll_force = np.empty((mach_grid.size, alpha_grid.size), dtype=float)
        for i, mach in enumerate(mach_grid):
            for j, alpha_deg in enumerate(alpha_grid):
                roll_force[i, j] = roll_model.roll_force_coeff(
                    float(mach), math.radians(float(alpha_deg))
                )

        roll_damp = np.empty((mach_grid.size, damp_grid.size), dtype=float)
        hybrid = roll_model.mode in ("hybrid", "merged", "blend")
        # ``damping_coeff`` has an OpenRocket deadband in physical roll rate
        # (rad/s), not in the normalized p/V grid.  Sampling it with speed=1
        # and roll_rate=p/V made almost every tabulated point zero, removing
        # roll damping and causing runaway spin.  Use a representative speed
        # so p/V is converted back to a physical rate before evaluating the
        # deadband.  The raw damping expression is homogeneous in p/V.
        damping_speed = 1000.0
        for i, mach in enumerate(mach_grid):
            eta = roll_model.eta_3d_at(float(mach)) if hybrid else 1.0
            for j, rate_norm in enumerate(damp_grid):
                roll_damp[i, j] = (
                    roll_model.damping_coeff(
                        float(mach),
                        damping_speed,
                        float(rate_norm) * damping_speed,
                    ) * eta
                )

        # Four-axis roll damping table: Mach, alpha, physical roll rate,
        # and normalized roll rate.  The rate/normalized-rate pair keeps the
        # physical deadband and the p/V dependence explicit.
        rate_grid = np.array(
            [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
        )
        norm_grid = np.array(
            [0.0001, 0.0005, 0.001, 0.002, 0.005,
             0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
        )
        roll_damp4d = np.zeros(
            (mach_grid.size, alpha_grid.size,
             rate_grid.size, norm_grid.size), dtype=float
        )
        for i, mach in enumerate(mach_grid):
            eta = roll_model.eta_3d_at(float(mach)) if hybrid else 1.0
            for j, alpha_deg in enumerate(alpha_grid):
                for k, rate in enumerate(rate_grid):
                    for l, norm in enumerate(norm_grid):
                        if rate <= 0.1 or norm <= 0.0:
                            continue
                        speed = float(rate / norm)
                        roll_damp4d[i, j, k, l] = (
                            roll_model.damping_coeff(
                                float(mach), speed, float(rate)
                            ) * eta
                        )

        iset = len(sets)
        build_surface_table = False
        if build_surface_table:
            table_force, table_moment = _build_surface_table(
                surface, cp, surface_mach_grid,
                surface_alpha_grid, surface_phi_grid,
                surface_rate_grid,
            )
        else:
            table_force = np.zeros((
                surface_mach_grid.size, surface_alpha_grid.size,
                surface_phi_grid.size, surface_rate_grid.size, 3,
            ))
            table_moment = np.zeros_like(table_force)
        surface_forces.append(table_force)
        surface_moments.append(table_moment)
        surface_table_enabled.append(build_surface_table)

        for harmonic in (
            getattr(roll_model, "price_woods", None),
            getattr(roll_model, "body_vortex", None),
        ):
            if harmonic is None:
                continue
            sin_amp = np.zeros(
                (len(_HARM_KEYS), mach_grid.size, alpha_grid.size),
                dtype=float,
            )
            cos_amp = np.zeros_like(sin_amp)
            for i, mach in enumerate(mach_grid):
                for j, alpha_deg in enumerate(alpha_grid):
                    for k, key in enumerate(_HARM_KEYS):
                        sin_amp[k, i, j] = evaluate_amplitude(
                            harmonic.amplitudes.get(key, 0.0),
                            float(alpha_deg), float(mach),
                        )
                        cos_amp[k, i, j] = evaluate_amplitude(
                            harmonic.cos_amplitudes.get(key, 0.0),
                            float(alpha_deg), float(mach),
                        )
            harm_set.append(iset)
            harm_n.append(int(harmonic.n_fins))
            harm_phase.append(float(harmonic.phase_rad))
            harm_sin.append(sin_amp)
            harm_cos.append(cos_amp)

        hoult = getattr(roll_model, "hoult_vortex", None)
        if hoult is not None:
            table = np.zeros(
                (hoult_mach_grid.size, hoult_alpha_grid.size,
                 hoult_phi_grid.size, 6),
                dtype=float,
            )
            for i, mach in enumerate(hoult_mach_grid):
                cla = roll_model._clalpha_value(float(mach))
                for j, alpha_deg in enumerate(hoult_alpha_grid):
                    for k, phi in enumerate(hoult_phi_grid):
                        load = hoult.evaluate_load(
                            1.0, 1.0, float(mach),
                            math.radians(float(alpha_deg)),
                            float(phi),
                            cn_alpha=cla,
                            q=1.0,
                            z_cp_m=cp_z,
                        )
                        table[i, j, k, :3] = load.force_body
                        table[i, j, k, 3:] = load.moment_body
            hoult_set.append(iset)
            hoult_loads.append(table)

        lattice = getattr(roll_model, "vortex_lattice", None)
        if lattice is not None:
            table = np.zeros(
                (hoult_mach_grid.size, hoult_alpha_grid.size,
                 hoult_phi_grid.size),
                dtype=float,
            )
            for i, mach in enumerate(hoult_mach_grid):
                cla = roll_model._clalpha_value(float(mach))
                for j, alpha_deg in enumerate(hoult_alpha_grid):
                    for k, phi in enumerate(hoult_phi_grid):
                        result = lattice.evaluate(
                            1.0, 1.0, float(mach),
                            math.radians(float(alpha_deg)),
                            float(phi),
                            cn_alpha=cla,
                            q=1.0,
                        )
                        table[i, j, k] = float(result["moment_nm"])
            lattice_set.append(iset)
            lattice_loads.append(table)

        cos_phi = np.array([
            math.cos(2.0 * math.pi * k / n_fins) for k in range(n_fins)
        ])
        sin_phi = np.array([
            math.sin(2.0 * math.pi * k / n_fins) for k in range(n_fins)
        ])
        sets.append({
            "n_fins": n_fins,
            "start": total_fins,
            "cp_z": cp_z,
            "radial": radial,
            "cant": cant,
            "params": np.array([
                has_stall, stall_angle, stall_sharpness, post,
                cn_scale, force_scale, delta_scale, vortex_coeff,
                vortex_phase, side_force, pitch_yaw,
            ], dtype=float),
            "clalpha": clalpha,
            "cos_phi": cos_phi,
            "sin_phi": sin_phi,
            "roll_force": roll_force,
            "roll_damp": roll_damp,
        })
        total_fins += n_fins

    if not sets:
        return FinLoadTables.empty(mach_grid.size)

    return FinLoadTables(
        n_sets=len(sets),
        nfins=np.array([s["n_fins"] for s in sets], dtype=int),
        start=np.array([s["start"] for s in sets], dtype=int),
        cp_z=np.array([s["cp_z"] for s in sets], dtype=float),
        radial_cp=np.array([s["radial"] for s in sets], dtype=float),
        cant=np.array([s["cant"] for s in sets], dtype=float),
        params=np.vstack([s["params"] for s in sets]),
        clalpha=np.vstack([s["clalpha"] for s in sets]),
        cos_phi=np.concatenate([s["cos_phi"] for s in sets]),
        sin_phi=np.concatenate([s["sin_phi"] for s in sets]),
        alpha_grid_deg=alpha_grid,
        roll_force=np.stack([s["roll_force"] for s in sets]),
        damp_grid=damp_grid,
        roll_damp=np.stack([s["roll_damp"] for s in sets]),
        cld_omega=np.array([
            2.0 * s["roll_damp"][:, 1] / damp_grid[1]
            for s in sets
        ]),
        cld_table=np.stack([
            np.where(
                damp_grid[None, :] > 0.0,
                2.0 * s["roll_damp"] / np.maximum(
                    damp_grid[None, :], 1e-12
                ),
                0.0,
            )
            for s in sets
        ]),
        roll_damp4d=np.stack([roll_damp4d] * len(sets)),
        damp_rate_grid=rate_grid,
        damp_norm_grid=norm_grid,
        harm_set=np.asarray(harm_set, dtype=int),
        harm_n=np.asarray(harm_n, dtype=int),
        harm_phase=np.asarray(harm_phase, dtype=float),
        harm_sin=(
            np.stack(harm_sin) if harm_sin
            else np.empty((0, len(_HARM_KEYS), mach_grid.size, alpha_grid.size))
        ),
        harm_cos=(
            np.stack(harm_cos) if harm_cos
            else np.empty((0, len(_HARM_KEYS), mach_grid.size, alpha_grid.size))
        ),
        hoult_set=np.asarray(hoult_set, dtype=int),
        hoult_mach_grid=hoult_mach_grid,
        hoult_alpha_grid_deg=hoult_alpha_grid,
        hoult_phi_grid_rad=hoult_phi_grid,
        hoult_load=(
            np.stack(hoult_loads) if hoult_loads
            else np.empty(
                (0, hoult_mach_grid.size, hoult_alpha_grid.size,
                 hoult_phi_grid.size, 6)
            )
        ),
        lattice_set=np.asarray(lattice_set, dtype=int),
        lattice_load=(
            np.stack(lattice_loads) if lattice_loads
            else np.empty(
                (0, hoult_mach_grid.size, hoult_alpha_grid.size,
                 hoult_phi_grid.size)
            )
        ),
        surface_force=np.stack(surface_forces),
        surface_moment=np.stack(surface_moments),
        surface_mach_grid=surface_mach_grid,
        surface_alpha_grid_deg=surface_alpha_grid,
        surface_phi_grid_rad=surface_phi_grid,
        surface_rate_grid=surface_rate_grid,
        surface_table_enabled=np.asarray(
            surface_table_enabled, dtype=np.bool_
        ),
        native_clf_delta=(
            np.vstack(native_clf_deltas) if native_clf_deltas
            else np.empty((0, mach_grid.size))
        ),
        native_cld_omega=(
            np.vstack(native_cld_omegas) if native_cld_omegas
            else np.empty((0, mach_grid.size))
        ),
    )
