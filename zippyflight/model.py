"""Precomputed arrays for the specialized ascent 6DOF kernel."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .drag import DragSurface
from .fin_loads import FinLoadTables, build_fin_load_tables


@dataclass
class AscentModel:
    time_s: np.ndarray
    mass_kg: np.ndarray
    cg_m: np.ndarray
    ixx_kgm2: np.ndarray
    iyy_kgm2: np.ndarray
    izz_kgm2: np.ndarray
    dry_mass_kg: float
    dry_ixx_kgm2: float
    dry_izz_kgm2: float
    motor_ixx_kgm2: np.ndarray
    motor_izz_kgm2: np.ndarray
    motor_ixx_dot_kgm2_s: np.ndarray
    motor_izz_dot_kgm2_s: np.ndarray
    propellant_mass_kg: np.ndarray
    mass_flow_rate_kg_s: np.ndarray
    jet_b_m: float
    jet_c_m: float
    nozzle_radius_m: float
    thrust_n: np.ndarray
    burn_start_s: float
    burn_out_s: float
    reference_pressure_pa: float
    nozzle_area_m2: float
    z_grid_m: np.ndarray
    density_kg_m3: np.ndarray
    pressure_pa: np.ndarray
    sound_speed_m_s: np.ndarray
    gravity_m_s2: np.ndarray
    wind_x_m_s: np.ndarray
    wind_y_m_s: np.ndarray
    viscosity_kg_m_s: np.ndarray
    mach_grid: np.ndarray
    cna_per_rad: np.ndarray
    cp_from_nose_m: np.ndarray
    cp_position_mach: np.ndarray
    static_margin_time: np.ndarray
    cd_power_on: np.ndarray
    cd_power_off: np.ndarray
    reference_area_m2: float
    reference_diameter_m: float
    total_length_m: float
    cdm_from_tail_m: float
    launch_elevation_m: float
    rail_inclination_deg: float = 90.0
    rail_heading_deg: float = 0.0
    alpha_grid_deg: np.ndarray | None = None
    alpha_mach_grid: np.ndarray | None = None
    cna_grid: np.ndarray | None = None
    cp_grid: np.ndarray | None = None
    drag_mach_grid: np.ndarray | None = None
    drag_log_reynolds: np.ndarray | None = None
    cd_power_on_7d: np.ndarray | None = None
    cd_power_off_7d: np.ndarray | None = None
    fin_loads: object | None = None
    generalized: np.ndarray | None = None

    @classmethod
    def from_rocketpy(
        cls,
        environment,
        rocket,
        aero_surface,
        *,
        time_end_s: float = 30.0,
        n_time: int = 600,
        n_atm: int = 400,
        n_mach: int = 160,
        n_reynolds: int = 16,
    ) -> "AscentModel":
        motor = rocket.motor
        burn_start = float(getattr(motor, "burn_start_time", 0.0) or 0.0)
        burn_out = float(getattr(motor, "burn_out_time", 0.0) or 0.0)
        # Mass, thrust, and inertia are time-varying only during the motor
        # burn.  Keep the table dense over the burn and clamp after burnout;
        # stretching 600 samples over a 120 s ascent would alias the thrust.
        burn_window = max(burn_out + 2.0, 5.0)
        time_end = max(burn_window, min(float(time_end_s), 10.0))
        t_grid = np.linspace(0.0, time_end, int(n_time))

        mass = np.array([float(rocket.total_mass(t)) for t in t_grid])
        cg = np.array([float(rocket.center_of_mass(t)) for t in t_grid])
        ixx = np.zeros_like(t_grid)
        iyy = np.zeros_like(t_grid)
        izz = np.zeros_like(t_grid)
        inertia_full = np.zeros((t_grid.size, 3, 3), dtype=float)
        inertia_dot_full = np.zeros((t_grid.size, 3, 3), dtype=float)
        for idx, t in enumerate(t_grid):
            inertia = np.asarray(rocket.get_inertia_tensor_at_time(t), dtype=float)
            inertia_full[idx] = inertia
            ixx[idx] = inertia[0, 0]
            iyy[idx] = inertia[1, 1]
            izz[idx] = inertia[2, 2]
            try:
                inertia_dot_full[idx] = np.asarray(
                    rocket.get_inertia_tensor_derivative_at_time(t),
                    dtype=float,
                )
            except Exception:
                inertia_dot_full[idx] = 0.0

        thrust = np.array([
            float(motor.thrust(t)) if burn_start <= t <= burn_out else 0.0
            for t in t_grid
        ])

        # RocketPy's 6DOF equations separate the dry rocket from the motor
        # propellant.  Keep those terms so the compiled angular and linear
        # accelerations can include jet damping and inertia derivatives.
        try:
            dry_mass = float(rocket.dry_mass)
            dry_ixx = float(rocket.dry_I_11)
            dry_izz = float(rocket.dry_I_33)
        except Exception:
            dry_mass = float(rocket.total_mass(0.0))
            dry_ixx = float(ixx[0])
            dry_izz = float(izz[0])

        def _sample_function(function, default=0.0):
            values = np.empty_like(t_grid)
            for idx, t in enumerate(t_grid):
                try:
                    values[idx] = float(function(t))
                except Exception:
                    values[idx] = float(default)
            return values

        motor_ixx = _sample_function(getattr(motor, "I_11", None), 0.0)
        motor_izz = _sample_function(getattr(motor, "I_33", None), 0.0)
        try:
            motor_ixx_dot = np.array([
                float(motor.I_11.differentiate(t, dx=1e-6))
                for t in t_grid
            ])
        except Exception:
            motor_ixx_dot = np.zeros_like(t_grid)
        try:
            motor_izz_dot = np.array([
                float(motor.I_33.differentiate(t, dx=1e-6))
                for t in t_grid
            ])
        except Exception:
            motor_izz_dot = np.zeros_like(t_grid)
        propellant_mass = _sample_function(
            getattr(motor, "propellant_mass", None), 0.0
        )
        mass_flow_rate = _sample_function(
            getattr(motor, "mass_flow_rate", None), 0.0
        )
        try:
            jet_b = -(
                float(rocket.center_of_propellant_position.get_value_opt(0.0))
                - float(rocket.center_of_dry_mass_position)
            ) * float(rocket._csys)
        except Exception:
            jet_b = 0.0
        try:
            jet_c = float(rocket.nozzle_to_cdm)
        except Exception:
            jet_c = 0.0
        try:
            nozzle_radius = float(motor.nozzle_radius)
        except Exception:
            nozzle_radius = 0.0

        # Keep fine resolution near the launch site, but cover the full
        # upper-atmosphere range used by high-altitude sustainers.  A fixed
        # launch+20 km grid would clamp density above 20 km and make the
        # compiled drag far too large.
        z_lo = float(environment.elevation) - 100.0
        z_mid = float(environment.elevation) + 20000.0
        z_hi = float(environment.elevation) + 200000.0
        low = np.linspace(z_lo, z_mid, max(int(n_atm) // 2, 4))
        high = np.linspace(z_mid, z_hi, max(int(n_atm) - len(low) + 1, 4))
        z_grid = np.concatenate((low, high[1:]))
        density = np.array([float(environment.density(z)) for z in z_grid])
        pressure = np.array([float(environment.pressure(z)) for z in z_grid])
        sound = np.array([float(environment.speed_of_sound(z)) for z in z_grid])
        try:
            gravity = np.array([
                float(environment.gravity(z)) for z in z_grid
            ])
        except Exception:
            gravity = np.full_like(z_grid, 9.80665)
        wind_x = np.array([float(environment.wind_velocity_x(z)) for z in z_grid])
        wind_y = np.array([float(environment.wind_velocity_y(z)) for z in z_grid])
        try:
            viscosity = np.array([
                float(environment.dynamic_viscosity(z)) for z in z_grid
            ])
        except Exception:
            viscosity = np.full_like(z_grid, 1.8e-5)

        mach_grid = np.linspace(0.02, 10.0, int(n_mach))
        cd_on = np.array([float(rocket.power_on_drag(m)) for m in mach_grid])
        cd_off = np.array([float(rocket.power_off_drag(m)) for m in mach_grid])
        try:
            drag_surface = DragSurface.from_rocketpy(
                rocket, mach_grid, n_reynolds=n_reynolds
            )
        except Exception:
            log_re = np.linspace(3.0, 9.0, max(int(n_reynolds), 4))
            drag_surface = DragSurface(
                mach_grid=mach_grid,
                log_reynolds_grid=log_re,
                cd_power_on=np.tile(cd_on, (log_re.size, 1)),
                cd_power_off=np.tile(cd_off, (log_re.size, 1)),
            )

        alpha_grid = np.array([0.0], dtype=float)
        alpha_mach_grid = mach_grid.copy()
        if aero_surface is None:
            cna = np.full_like(mach_grid, 2.0)
            cp_nose = np.full_like(mach_grid, 0.5 * float(rocket.radius) * 2.0)
            cdm_from_tail = 0.0
            cna_grid = cna[:, None]
            cp_grid = cp_nose[:, None]
        else:
            aero_mach = np.asarray(aero_surface.mach_vec, dtype=float)
            cna = np.interp(mach_grid, aero_mach, aero_surface.cna_vec)
            cp_nose = np.interp(
                mach_grid, aero_mach, aero_surface.cp_from_nose_vec
            )
            cdm_from_tail = float(aero_surface.cdm_from_tail)
            raw_alpha = getattr(aero_surface, "alpha_grid_deg", None)
            raw_mach = getattr(aero_surface, "alpha_mach_grid", None)
            raw_cna = getattr(aero_surface, "cna_grid", None)
            raw_cp = getattr(aero_surface, "cp_grid", None)
            if (
                raw_alpha is not None and raw_mach is not None
                and raw_cna is not None and raw_cp is not None
            ):
                alpha_grid = np.asarray(raw_alpha, dtype=float)
                alpha_mach_grid = np.asarray(raw_mach, dtype=float)
                cna_grid = np.asarray(raw_cna, dtype=float)
                cp_grid = np.asarray(raw_cp, dtype=float)
            else:
                cna_grid = cna[:, None]
                cp_grid = cp_nose[:, None]

        try:
            fin_loads = build_fin_load_tables(rocket, mach_grid)
        except Exception:
            fin_loads = FinLoadTables.empty(mach_grid.size)

        try:
            cp_position = np.array([
                float(rocket.cp_position(m)) for m in mach_grid
            ])
        except Exception:
            cp_position = cp_nose.copy()
        try:
            static_margin = np.array([
                float(rocket.static_margin(t)) for t in t_grid
            ])
        except Exception:
            static_margin = np.zeros_like(t_grid)

        # Generalized 6DOF terms used by RocketPy's u_dot_generalized.
        # Columns: r_CM, r_CM_dot, r_CM_ddot, mass_dot, mass_ddot,
        # Ixx_dot, Iyy_dot, Izz_dot, Sxx, Syy, Szz, nozzle_to_cdm.
        def _scalar_values(function, default=0.0, derivative=0):
            values = np.empty_like(t_grid)
            for idx, tt in enumerate(t_grid):
                try:
                    if derivative == 0:
                        value = function.get_value_opt(tt)
                    elif derivative == 1:
                        value = function.differentiate_complex_step(tt)
                    else:
                        value = function.differentiate(tt, order=derivative)
                    values[idx] = float(value)
                except Exception:
                    values[idx] = float(default)
            return values

        mass_flow = _scalar_values(
            getattr(rocket, "total_mass_flow_rate", None), 0.0
        ) if getattr(rocket, "total_mass_flow_rate", None) is not None else np.zeros_like(t_grid)
        mass_flow_dot = _scalar_values(
            getattr(rocket, "total_mass_flow_rate", None), 0.0, 1
        ) if getattr(rocket, "total_mass_flow_rate", None) is not None else np.zeros_like(t_grid)
        com_function = getattr(rocket, "com_to_cdm_function", None)
        r_cm = _scalar_values(com_function, 0.0) if com_function is not None else np.zeros_like(t_grid)
        r_cm_dot = _scalar_values(com_function, 0.0, 1) if com_function is not None else np.zeros_like(t_grid)
        r_cm_ddot = _scalar_values(com_function, 0.0, 2) if com_function is not None else np.zeros_like(t_grid)
        ixx_dot = np.zeros_like(t_grid)
        iyy_dot = np.zeros_like(t_grid)
        izz_dot = np.zeros_like(t_grid)
        inertia_dot_full = np.zeros((t_grid.size, 3, 3), dtype=float)
        try:
            for idx, tt in enumerate(t_grid):
                i_dot = np.asarray(
                    rocket.get_inertia_tensor_derivative_at_time(tt),
                    dtype=float,
                )
                inertia_dot_full[idx] = i_dot
                ixx_dot[idx] = float(i_dot[0, 0])
                iyy_dot[idx] = float(i_dot[1, 1])
                izz_dot[idx] = float(i_dot[2, 2])
        except Exception:
            pass
        try:
            gyration = np.asarray(rocket.nozzle_gyration_tensor, dtype=float)
            gxx = float(gyration[0, 0])
            gyy = float(gyration[1, 1])
            gzz = float(gyration[2, 2])
        except Exception:
            gyration = np.zeros((3, 3), dtype=float)
            gxx = gyy = gzz = 0.0
        try:
            nozzle_to_cdm = float(rocket.nozzle_to_cdm)
        except Exception:
            nozzle_to_cdm = 0.0
        try:
            earth_rotation = np.asarray(
                environment.earth_rotation_vector, dtype=float
            )
        except Exception:
            earth_rotation = np.zeros(3)
        generalized = np.column_stack((
            r_cm, r_cm_dot, r_cm_ddot, mass_flow, mass_flow_dot,
            ixx_dot, iyy_dot, izz_dot,
            np.full_like(t_grid, gxx),
            np.full_like(t_grid, gyy),
            np.full_like(t_grid, gzz),
            np.full_like(t_grid, nozzle_to_cdm),
            np.full_like(t_grid, float(earth_rotation[0])),
            np.full_like(t_grid, float(earth_rotation[1])),
            np.full_like(t_grid, float(earth_rotation[2])),
            inertia_full.reshape(t_grid.size, 9),
            inertia_dot_full.reshape(t_grid.size, 9),
            np.tile(gyration.reshape(9), (t_grid.size, 1)),
        ))

        return cls(
            time_s=t_grid,
            mass_kg=mass,
            cg_m=cg,
            ixx_kgm2=ixx,
            iyy_kgm2=iyy,
            izz_kgm2=izz,
            dry_mass_kg=dry_mass,
            dry_ixx_kgm2=dry_ixx,
            dry_izz_kgm2=dry_izz,
            motor_ixx_kgm2=motor_ixx,
            motor_izz_kgm2=motor_izz,
            motor_ixx_dot_kgm2_s=motor_ixx_dot,
            motor_izz_dot_kgm2_s=motor_izz_dot,
            propellant_mass_kg=propellant_mass,
            mass_flow_rate_kg_s=mass_flow_rate,
            jet_b_m=jet_b,
            jet_c_m=jet_c,
            nozzle_radius_m=nozzle_radius,
            thrust_n=thrust,
            burn_start_s=burn_start,
            burn_out_s=burn_out,
            reference_pressure_pa=float(getattr(motor, "reference_pressure", 0.0) or 0.0),
            nozzle_area_m2=float(getattr(motor, "nozzle_area", 0.0) or 0.0),
            z_grid_m=z_grid,
            density_kg_m3=density,
            pressure_pa=pressure,
            sound_speed_m_s=sound,
            gravity_m_s2=gravity,
            wind_x_m_s=wind_x,
            wind_y_m_s=wind_y,
            viscosity_kg_m_s=viscosity,
            mach_grid=mach_grid,
            cna_per_rad=cna,
            cp_from_nose_m=cp_nose,
            cp_position_mach=cp_position,
            static_margin_time=static_margin,
            cd_power_on=cd_on,
            cd_power_off=cd_off,
            reference_area_m2=float(rocket.area),
            reference_diameter_m=2.0 * float(rocket.radius),
            total_length_m=float(aero_surface.total_len if aero_surface else 1.0),
            cdm_from_tail_m=cdm_from_tail,
            launch_elevation_m=float(environment.elevation),
            alpha_grid_deg=alpha_grid,
            alpha_mach_grid=alpha_mach_grid,
            cna_grid=cna_grid,
            cp_grid=cp_grid,
            drag_mach_grid=drag_surface.mach_grid,
            drag_log_reynolds=drag_surface.log_reynolds_grid,
            cd_power_on_7d=drag_surface.cd_power_on,
            cd_power_off_7d=drag_surface.cd_power_off,
            fin_loads=fin_loads,
            generalized=generalized,
        )
