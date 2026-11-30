"""Build and run the specialized ascent 6DOF kernel."""

from __future__ import annotations

import math

import numpy as np

from .kernel import integrate_rk4
from .model import AscentModel
from .result import AscentResult


def _quaternion_from_body_z(direction):
    d = np.asarray(direction, dtype=float)
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    z_axis = np.array([0.0, 0.0, 1.0])
    dot = float(np.clip(np.dot(z_axis, d), -1.0, 1.0))
    if dot > 1.0 - 1e-12:
        return 1.0, 0.0, 0.0, 0.0
    if dot < -1.0 + 1e-12:
        return 0.0, 1.0, 0.0, 0.0
    axis = np.cross(z_axis, d)
    axis_norm = float(np.linalg.norm(axis))
    axis /= axis_norm
    half = 0.5 * math.acos(dot)
    s = math.sin(half)
    return math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s


class _NativeAeroSurface:
    """Adapter for a normal RocketPy rocket without the RamSTARS surface."""

    def __init__(self, rocket):
        self.mach_vec = np.linspace(0.02, 10.0, 160)
        total_len = 0.0
        for surface, position in rocket.aerodynamic_surfaces:
            try:
                total_len = max(
                    total_len,
                    float(position) + float(
                        getattr(surface, "reference_length", 0.0)
                    ),
                )
            except Exception:
                continue
        if total_len <= 0.0:
            total_len = 2.0 * float(rocket.radius) * 10.0

        cla = getattr(rocket, "total_lift_coeff_der", None)
        cp = getattr(rocket, "cp_position", None)
        if cla is None or cp is None:
            raise ValueError(
                "RocketPy rocket has no usable lift/CP functions"
            )
        self.cna_vec = np.array([
            max(float(cla(m)), 0.0) for m in self.mach_vec
        ])
        cpa = np.array([
            float(cp(m)) for m in self.mach_vec
        ])
        self.cp_from_nose_vec = np.clip(cpa, 0.0, total_len)
        self.total_len = float(total_len)
        self.cdm_from_tail = 0.0
        self.alpha_grid_deg = np.array([0.0])
        self.alpha_mach_grid = self.mach_vec.copy()
        self.cna_grid = self.cna_vec[:, None]
        self.cp_grid = self.cp_from_nose_vec[:, None]


def find_aero_surface(rocket):
    for surface, _position in rocket.aerodynamic_surfaces:
        if hasattr(surface, "mach_vec") and hasattr(surface, "cna_vec"):
            return surface
    return _NativeAeroSurface(rocket)


def initial_state(model, inclination_deg=90.0, heading_deg=0.0):
    """Build the 13-state initial vector for a rail launch."""
    # RocketPy's rail inclination is measured from the horizontal; convert
    # to the elevation angle of the body z-axis above the local horizon.
    elevation = math.radians(90.0 - float(inclination_deg))
    heading = math.radians(float(heading_deg))
    direction = np.array([
        math.sin(elevation) * math.sin(heading),
        math.sin(elevation) * math.cos(heading),
        math.cos(elevation),
    ])
    q0, q1, q2, q3 = _quaternion_from_body_z(direction)
    return np.array([
        0.0, 0.0, model.launch_elevation_m,
        0.0, 0.0, 0.0,
        q0, q1, q2, q3,
        0.0, 0.0, 0.0,
    ], dtype=float)


def simulate_ascent(
    environment,
    rocket,
    *,
    aero_surface=None,
    rail_inclination_deg=90.0,
    rail_heading_deg=0.0,
    rail_length_m=5.0,
    time_end_s=60.0,
    dt_s=0.005,
    model_time_end_s=30.0,
    airbrake_max_area_m2=0.0,
    airbrake_target_apogee_m=0.0,
    airbrake_gain=0.0,
    airbrake_min_mach=0.5,
    extra_drag_area_m2=0.0,
):
    """Run the compiled ascent kernel for a RocketPy Environment/Rocket pair."""
    if aero_surface is None:
        aero_surface = find_aero_surface(rocket)
    model = AscentModel.from_rocketpy(
        environment,
        rocket,
        aero_surface,
        time_end_s=model_time_end_s,
    )

    y0 = initial_state(model, rail_inclination_deg, rail_heading_deg)

    airbrake_params = np.array([
        float(airbrake_max_area_m2),
        float(airbrake_target_apogee_m),
        float(airbrake_gain),
        float(airbrake_min_mach),
        float(model.launch_elevation_m),
    ], dtype=float)
    times, states = integrate_rk4(
        y0, float(time_end_s), float(dt_s),
        model.time_s, model.mass_kg, model.ixx_kgm2,
        model.iyy_kgm2, model.izz_kgm2,
        model.dry_mass_kg, model.dry_ixx_kgm2, model.dry_izz_kgm2,
        model.motor_ixx_kgm2, model.motor_izz_kgm2,
        model.motor_ixx_dot_kgm2_s, model.motor_izz_dot_kgm2_s,
        model.propellant_mass_kg, model.mass_flow_rate_kg_s,
        model.jet_b_m, model.jet_c_m, model.nozzle_radius_m,
        model.thrust_n,
        model.burn_start_s, model.burn_out_s,
        model.reference_pressure_pa, model.nozzle_area_m2,
        model.z_grid_m, model.density_kg_m3, model.pressure_pa,
        model.sound_speed_m_s, model.gravity_m_s2,
        model.wind_x_m_s, model.wind_y_m_s,
        model.mach_grid, model.cna_per_rad, model.cp_from_nose_m,
        model.alpha_grid_deg, model.alpha_mach_grid,
        model.cna_grid, model.cp_grid,
        model.cd_power_on, model.cd_power_off,
        model.drag_mach_grid, model.drag_log_reynolds,
        model.cd_power_on_7d, model.cd_power_off_7d,
        model.reference_diameter_m, model.viscosity_kg_m_s,
        model.reference_area_m2, model.total_length_m,
        model.cdm_from_tail_m,
        airbrake_params, float(extra_drag_area_m2),
        *model.fin_loads.kernel_args(),
    )
    return AscentResult(
        times, states, model, rail_length_m=rail_length_m,
        environment=environment,
    )
