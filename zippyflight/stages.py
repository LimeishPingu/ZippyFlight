"""Automatic booster/sustainer phase construction from an OpenRocket file."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import os

import numpy as np

try:
    from ork_importer import (
        build_rocketpy_objects,
        compute_asymmetric_mass_properties,
        load_openrocket_config,
        ork_stage_count,
    )
except ImportError:  # standalone package without the RamSTARS ORK importer
    build_rocketpy_objects = None
    compute_asymmetric_mass_properties = None
    load_openrocket_config = None
    ork_stage_count = None

from .cache import default_cache, model_key
from .model import AscentModel


class _ModelEnvironment:
    """Small environment adapter used when a cached model has no RocketPy env."""

    def __init__(self, model):
        self.model = model
        self.elevation = float(model.launch_elevation_m)

    def _at(self, values, z):
        return np.interp(z, self.model.z_grid_m, values)

    def density(self, z):
        return self._at(self.model.density_kg_m3, z)

    def pressure(self, z):
        return self._at(self.model.pressure_pa, z)

    def speed_of_sound(self, z):
        return self._at(self.model.sound_speed_m_s, z)

    def gravity(self, z):
        return self._at(self.model.gravity_m_s2, z)

    def wind_velocity_x(self, z):
        return self._at(self.model.wind_x_m_s, z)

    def wind_velocity_y(self, z):
        return self._at(self.model.wind_y_m_s, z)


def _environment_from_model(model):
    return _ModelEnvironment(model)
from .phases import (
    PhaseSpec,
    build_recovery_phases,
    disperse_parachutes,
    parachute_specs,
    run_phases,
)
from .result import AscentResult
from .run import find_aero_surface


def _require_ork_importer():
    if load_openrocket_config is None or ork_stage_count is None:
        raise RuntimeError(
            "ORK-based staging/single-stage simulation requires the "
            "RamSTARS 'ork_importer' module on PYTHONPATH.  Use the "
            "CompiledFlight facade with RocketPy objects for a "
            "self-contained run."
        )


def _stage_model(config, elevation_m, method="rasaero", time_end_s=60.0,
                 *, include_motor=True, local_skin_friction=None,
                 drag_scale=1.0, drag_alpha_deg=0.0, k_roughness=None,
                 roll_model=None, roll_3d_factor=None,
                 nozzle_exit_diameter_m=None, fin_cant_deg=None,
                 cache=None):
    config = dict(config)
    if k_roughness is not None:
        config["k_roughness"] = float(k_roughness)
    key = None
    if cache is not None:
        key = model_key(
            config,
            elevation_m=elevation_m,
            method=method,
            time_end_s=time_end_s,
            include_motor=include_motor,
            local_skin_friction=local_skin_friction,
            drag_scale=drag_scale,
            drag_alpha_deg=drag_alpha_deg,
            k_roughness=k_roughness,
            roll_model=roll_model,
            roll_3d_factor=roll_3d_factor,
            nozzle_exit_diameter_m=nozzle_exit_diameter_m,
        )
        cached = cache.get(key)
        if cached is not None:
            # RocketPy objects are not cached because they contain local
            # closures; the caller receives the cached model only.
            return None, None, cached
    if build_rocketpy_objects is None:
        raise RuntimeError(
            "Building a compiled model requires the RamSTARS "
            "'ork_importer' module on PYTHONPATH."
        )
    env, rocket, _curves = build_rocketpy_objects(
        config,
        supersonic_method=method,
        elevation_m=elevation_m,
        include_motor=include_motor,
        local_skin_friction=local_skin_friction,
        drag_scale=float(drag_scale),
        drag_alpha_deg=float(drag_alpha_deg),
        roll_model=roll_model,
        roll_3d_factor=roll_3d_factor,
        nozzle_exit_diameter_m=nozzle_exit_diameter_m,
    )
    model = AscentModel.from_rocketpy(
        env,
        rocket,
        find_aero_surface(rocket),
        time_end_s=time_end_s,
    )
    if fin_cant_deg is not None and model.fin_loads is not None:
        # Keep the OpenRocket roll-forcing table generated from the override
        # and update the local fin-cant array as well, so fin-stall-enabled
        # configurations use the same cant.  Small cant values can still
        # excite strong roll coupling in the compiled 6DOF equations.
        fin_loads = model.fin_loads
        model = replace(
            model,
            fin_loads=replace(
                fin_loads,
                cant=np.full_like(
                    fin_loads.cant, math.radians(float(fin_cant_deg))
                ),
            ),
        )
    if cache is not None and key is not None:
        cache.put(key, model)
    return env, rocket, model


def _installed_motor_mass(config):
    motor = config.get("motor") or {}
    return max(
        float(motor.get("dry_mass", 0.0) or 0.0)
        + float(motor.get("grain_mass", 0.0) or 0.0),
        0.0,
    )


def _motor_center_from_nose(config):
    motor = config.get("motor") or {}
    total_len = float(config.get("total_len", 0.0) or 0.0)
    motor_len = float(motor.get("length_m", 0.0) or 0.0)
    if total_len <= 0.0 or motor_len <= 0.0:
        return 0.0
    return max(0.0, total_len - 0.5 * motor_len)


def _with_point_mass(config, mass_kg, x_from_nose_m):
    mass = max(float(mass_kg or 0.0), 0.0)
    if mass <= 0.0:
        return config
    props = compute_asymmetric_mass_properties(
        float(config.get("dry_mass", 0.0) or 0.0),
        float(config.get("dry_cg", 0.0) or 0.0),
        config.get("dry_inertia", (0.0, 0.0, 0.0)),
        mass,
        float(x_from_nose_m or 0.0),
        0.0,
    )
    updated = dict(config)
    updated["dry_mass"] = float(props["mass_kg"])
    updated["dry_cg"] = float(props["cg_axial_m"])
    updated["dry_inertia"] = tuple(float(v) for v in props["inertia6"])
    updated["installed_motor_mass_kg"] = mass
    updated["installed_motor_x_m"] = float(x_from_nose_m or 0.0)
    return updated


def _with_stage_overrides(
    config,
    *,
    cg_offset_m=0.0,
    fin_cant_deg=None,
    local_skin_friction=None,
    skin_friction_model=None,
    k_roughness_m=None,
    nozzle_exit_diameter_m=None,
):
    """Apply user aero/mass overrides before the stage model is built.

    ``dry_cg`` is measured from the nose.  A positive ``cg_offset_m`` moves
    the centre of mass aft.  Fin-cant and nozzle overrides replace the values
    read from the OpenRocket file.
    """
    updated = dict(config)
    if abs(float(cg_offset_m or 0.0)) > 0.0:
        updated["dry_cg"] = (
            float(updated.get("dry_cg", 0.0) or 0.0)
            + float(cg_offset_m)
        )
    fins = dict(updated.get("fins") or {})
    if fin_cant_deg is not None and fins:
        cant = float(fin_cant_deg)
        fins["cant"] = cant
        extras = [
            dict(item) for item in (fins.get("extra_fins") or [])
        ]
        for item in extras:
            item["cant"] = cant
        if extras:
            fins["extra_fins"] = extras
        updated["fins"] = fins
    if local_skin_friction is not None:
        updated["local_skin_friction"] = bool(local_skin_friction)
    if skin_friction_model:
        updated["local_skin_friction_model"] = str(skin_friction_model)
    if k_roughness_m is not None:
        updated["k_roughness"] = max(float(k_roughness_m), 1e-9)
    if nozzle_exit_diameter_m is not None:
        diameter = max(float(nozzle_exit_diameter_m), 0.0)
        if diameter > 0.0:
            motor = dict(updated.get("motor") or {})
            motor["nozzle_exit_diameter_m"] = diameter
            motor["nozzle_radius"] = max(0.5 * diameter, 1e-4)
            updated["motor"] = motor
    return updated


def _full_stack_config(full_config, booster_config, sustainer_config):
    stack = dict(full_config)
    stack["motor"] = dict(booster_config.get("motor") or {})
    stack["motor_designation"] = booster_config.get("motor_designation")
    stack["embedded_motor_path"] = booster_config.get("embedded_motor_path")
    stack["suppress_parachutes"] = True
    stack["parachutes"] = []
    stack["parachutes_all"] = []
    stack["deployment"] = None
    stack = _with_point_mass(
        stack,
        _installed_motor_mass(sustainer_config),
        _motor_center_from_nose(sustainer_config),
    )
    return stack


def _interstage_area(config):
    sections = list(config.get("body_sections") or [])
    area = 0.0
    for section in sections:
        if section.get("kind") != "transition":
            continue
        d0 = float(section.get("d_front", 0.0) or 0.0)
        d1 = float(section.get("d_aft", 0.0) or 0.0)
        if d0 <= 0.0 or d1 <= 0.0:
            continue
        area = max(area, abs(np.pi * (d0 * d0 - d1 * d1) / 4.0))
    return float(area)


def _base_area(config):
    diameters = []
    for section in config.get("body_sections") or []:
        for key in ("d_front", "d_aft"):
            value = float(section.get(key, 0.0) or 0.0)
            if value > 0.0:
                diameters.append(value)
    if not diameters:
        return 0.0
    diameter = max(diameters)
    return float(np.pi * diameter * diameter / 4.0)


def _constant_model_at(model, time_s):
    """Return a no-thrust model with frozen mass, CG, and inertia."""
    t_ref = float(np.clip(time_s, model.time_s[0], model.time_s[-1]))
    mass = float(np.interp(t_ref, model.time_s, model.mass_kg))
    cg = float(np.interp(t_ref, model.time_s, model.cg_m))
    ixx = float(np.interp(t_ref, model.time_s, model.ixx_kgm2))
    iyy = float(np.interp(t_ref, model.time_s, model.iyy_kgm2))
    izz = float(np.interp(t_ref, model.time_s, model.izz_kgm2))
    return replace(
        model,
        mass_kg=np.full_like(model.mass_kg, mass),
        cg_m=np.full_like(model.cg_m, cg),
        ixx_kgm2=np.full_like(model.ixx_kgm2, ixx),
        iyy_kgm2=np.full_like(model.iyy_kgm2, iyy),
        izz_kgm2=np.full_like(model.izz_kgm2, izz),
        thrust_n=np.zeros_like(model.thrust_n),
        burn_start_s=0.0,
        burn_out_s=0.0,
    )


def _without_thrust(model):
    # Kept as a convenience name; freeze at the beginning of the stage.
    return _constant_model_at(model, model.time_s[0])


def _with_wind_offset(model, u_offset, v_offset):
    """Add a sampled wind vector to a cached model without rebuilding it."""
    if abs(float(u_offset)) < 1e-12 and abs(float(v_offset)) < 1e-12:
        return model
    return replace(
        model,
        wind_x_m_s=model.wind_x_m_s + float(u_offset),
        wind_y_m_s=model.wind_y_m_s + float(v_offset),
    )


def _with_wind_profile(model, levels, altitude_ref="agl", mode="offset"):
    """Add or override a sampled multi-level wind profile."""
    if not levels:
        return model
    heights = []
    u_values = []
    v_values = []
    for level in levels:
        try:
            alt = float(level.get("altitude_m", 0.0))
            u = float(level.get("u_mps", 0.0))
            v = float(level.get("v_mps", 0.0))
        except Exception:
            continue
        heights.append(alt)
        u_values.append(u)
        v_values.append(v)
    if not heights:
        return model
    heights = np.asarray(heights, dtype=float)
    u_values = np.asarray(u_values, dtype=float)
    v_values = np.asarray(v_values, dtype=float)
    order = np.argsort(heights)
    heights = heights[order]
    u_values = u_values[order]
    v_values = v_values[order]
    if str(altitude_ref).lower() == "agl":
        heights = heights + model.launch_elevation_m
    profile_u = np.interp(model.z_grid_m, heights, u_values)
    profile_v = np.interp(model.z_grid_m, heights, v_values)
    if str(mode).lower() in ("override", "replace", "absolute"):
        new_u = profile_u
        new_v = profile_v
    else:
        new_u = model.wind_x_m_s + profile_u
        new_v = model.wind_y_m_s + profile_v
    return replace(model, wind_x_m_s=new_u, wind_y_m_s=new_v)


def _disperse_model(model, mass_scale=1.0, thrust_scale=1.0, cd_scale=1.0):
    """Apply cheap Monte Carlo factors to a cached compiled model."""
    mass_scale = float(mass_scale)
    thrust_scale = float(thrust_scale)
    cd_scale = float(cd_scale)
    if abs(mass_scale - 1.0) < 1e-12 and abs(thrust_scale - 1.0) < 1e-12 \
            and abs(cd_scale - 1.0) < 1e-12:
        return model
    inertia = mass_scale
    return replace(
        model,
        mass_kg=model.mass_kg * mass_scale,
        dry_mass_kg=model.dry_mass_kg * mass_scale,
        propellant_mass_kg=model.propellant_mass_kg * mass_scale,
        ixx_kgm2=model.ixx_kgm2 * inertia,
        iyy_kgm2=model.iyy_kgm2 * inertia,
        izz_kgm2=model.izz_kgm2 * inertia,
        dry_ixx_kgm2=model.dry_ixx_kgm2 * inertia,
        dry_izz_kgm2=model.dry_izz_kgm2 * inertia,
        motor_ixx_kgm2=model.motor_ixx_kgm2 * inertia,
        motor_izz_kgm2=model.motor_izz_kgm2 * inertia,
        motor_ixx_dot_kgm2_s=model.motor_ixx_dot_kgm2_s * inertia,
        motor_izz_dot_kgm2_s=model.motor_izz_dot_kgm2_s * inertia,
        thrust_n=model.thrust_n * thrust_scale,
        cd_power_on=model.cd_power_on * cd_scale,
        cd_power_off=model.cd_power_off * cd_scale,
        cd_power_on_7d=(
            None if model.cd_power_on_7d is None
            else model.cd_power_on_7d * cd_scale
        ),
        cd_power_off_7d=(
            None if model.cd_power_off_7d is None
            else model.cd_power_off_7d * cd_scale
        ),
    )


def build_two_stage_phases(
    ork_path,
    *,
    booster_stage=None,
    sustainer_stage=None,
    elevation_m=0.0,
    method="rasaero",
    separation="burnout",
    separation_time_s=None,
    separation_altitude_m=None,
    sustainer_ignition_delay_s=0.0,
    ascent_time_s=200.0,
    coast_time_s=0.0,
    interstage_duration_s=0.0,
    interstage_drag_area_m2=None,
    local_skin_friction=None,
    drag_scale=1.0,
    drag_alpha_deg=0.0,
    k_roughness=None,
):
    """Build booster/sustainer phase specs from a two-stage ORK file.

    OpenRocket's forward/sustainer stage is stage 0 and the aft/booster stage
    is the last stage, matching the existing RamSTARS two-stage convention.
    """
    _require_ork_importer()
    ork_path = os.path.abspath(os.path.expanduser(str(ork_path)))
    count = int(ork_stage_count(ork_path))
    if count < 2:
        raise ValueError("A two-stage or multi-stage ORK is required.")
    if sustainer_stage is None:
        sustainer_stage = 0
    if booster_stage is None:
        booster_stage = count - 1

    booster_config = load_openrocket_config(
        ork_path, stage_filter=booster_stage
    )
    sustainer_config = load_openrocket_config(
        ork_path, stage_filter=sustainer_stage
    )

    full_config = load_openrocket_config(ork_path)
    stack_config = _full_stack_config(
        full_config, booster_config, sustainer_config
    )
    booster_env, booster_rocket, stack_model = _stage_model(
        stack_config, elevation_m, method, ascent_time_s,
        local_skin_friction=local_skin_friction,
        drag_scale=drag_scale, drag_alpha_deg=drag_alpha_deg,
        k_roughness=k_roughness,
    )
    _sustainer_env, _sustainer_rocket, sustainer_model = _stage_model(
        sustainer_config, elevation_m, method, ascent_time_s,
        local_skin_friction=local_skin_friction,
        drag_scale=drag_scale, drag_alpha_deg=drag_alpha_deg,
        k_roughness=k_roughness,
    )
    booster_model = stack_model

    burner = getattr(booster_rocket.motor, "burn_out_time", None)
    if separation == "time":
        booster_duration = (
            float(separation_time_s)
            if separation_time_s is not None
            else float(burner or ascent_time_s)
        )
    elif separation == "altitude":
        # Let the phase manager truncate at the requested altitude.
        booster_duration = float(ascent_time_s)
    else:
        booster_duration = float(burner or ascent_time_s)

    booster_phase = PhaseSpec(
        "booster",
        booster_model,
        max(booster_duration, 0.01),
        stop_at_apogee=False,
    )
    if separation == "altitude":
        booster_phase.stop_at_altitude_m = (
            float(separation_altitude_m)
            if separation_altitude_m is not None else None
        )
    phases = [booster_phase]
    coast_model = _without_thrust(sustainer_model)
    if interstage_duration_s > 0.0:
        area = (
            _interstage_area(full_config)
            if interstage_drag_area_m2 is None
            else float(interstage_drag_area_m2)
        )
        phases.append(PhaseSpec(
            "interstage",
            coast_model,
            float(interstage_duration_s),
            extra_drag_area_m2=float(area),
            stop_at_apogee=False,
        ))
    if sustainer_ignition_delay_s > 0.0:
        phases.append(PhaseSpec(
            "separation coast",
            coast_model,
            float(sustainer_ignition_delay_s),
            stop_at_apogee=False,
        ))
    phases.append(PhaseSpec(
        "sustainer",
        sustainer_model,
        float(ascent_time_s),
        stop_at_apogee=True,
    ))
    return phases, booster_env, booster_rocket, sustainer_model


@dataclass
class StagedFlightResult:
    stack_result: AscentResult
    booster_result: AscentResult
    sustainer_result: AscentResult
    result: AscentResult
    separation_time_s: float
    separation_state: np.ndarray
    stack_model: AscentModel
    booster_model: AscentModel
    sustainer_model: AscentModel
    coast_model: AscentModel
    single_stage: bool = False


def simulate_single_stage(
    ork_path,
    *,
    elevation_m=0.0,
    method="rasaero",
    max_time_s=200.0,
    dt_s=0.005,
    rail_inclination_deg=85.0,
    rail_heading_deg=0.0,
    rail_length_m=5.0,
    local_skin_friction=None,
    drag_scale=1.0,
    drag_alpha_deg=0.0,
    k_roughness=None,
    cache=None,
    mass_scale=1.0,
    thrust_scale=1.0,
    cd_scale=1.0,
    cg_offset_m=0.0,
    fin_cant_deg=None,
    skin_friction_model=None,
    k_roughness_m=None,
    roll_model=None,
    roll_3d_factor=None,
    nozzle_exit_diameter_m=None,
    wind_u_offset_m_s=0.0,
    wind_v_offset_m_s=0.0,
    wind_profile=None,
    wind_profile_altitude_ref="agl",
    wind_profile_mode="offset",
    recovery_dt_s=0.05,
    recovery_cd_scale=1.0,
    recovery_lag_offset_s=0.0,
    recovery_inflation_scale=1.0,
    recovery_altitude_offset_m=0.0,
):
    """Fly a single-stage ORK through the compiled ascent kernel.

    Returns a :class:`StagedFlightResult`-compatible object with
    ``single_stage=True`` so callers can leave separation and booster fields
    undefined.
    """
    _require_ork_importer()
    ork_path = os.path.abspath(os.path.expanduser(str(ork_path)))
    if cache is None:
        cache = default_cache()
    elif cache is False:
        cache = None

    effective_roughness = (
        k_roughness_m if k_roughness_m is not None else k_roughness
    )
    override_kwargs = dict(
        cg_offset_m=cg_offset_m,
        fin_cant_deg=fin_cant_deg,
        local_skin_friction=local_skin_friction,
        skin_friction_model=skin_friction_model,
        k_roughness_m=k_roughness_m,
        nozzle_exit_diameter_m=nozzle_exit_diameter_m,
    )
    config = _with_stage_overrides(
        load_openrocket_config(ork_path), **override_kwargs
    )
    env, _rocket, model = _stage_model(
        config, elevation_m, method, max_time_s,
        local_skin_friction=local_skin_friction,
        drag_scale=drag_scale,
        drag_alpha_deg=drag_alpha_deg,
        k_roughness=effective_roughness,
        roll_model=roll_model,
        roll_3d_factor=roll_3d_factor,
        nozzle_exit_diameter_m=nozzle_exit_diameter_m,
        fin_cant_deg=fin_cant_deg,
        cache=cache,
    )
    model = _disperse_model(model, mass_scale, thrust_scale, cd_scale)
    model = _with_wind_profile(
        _with_wind_offset(model, wind_u_offset_m_s, wind_v_offset_m_s),
        wind_profile, wind_profile_altitude_ref, wind_profile_mode,
    )
    if env is None:
        env = _environment_from_model(model)

    phases = [PhaseSpec(
        "sustainer",
        model,
        float(max_time_s),
        stop_at_apogee=True,
    )]

    recovery_specs = parachute_specs(config)
    if (
        float(recovery_cd_scale) != 1.0
        or float(recovery_lag_offset_s) != 0.0
        or float(recovery_inflation_scale) != 1.0
        or float(recovery_altitude_offset_m) != 0.0
    ):
        recovery_specs = disperse_parachutes(
            recovery_specs,
            cd_scale=float(recovery_cd_scale),
            lag_offset_s=float(recovery_lag_offset_s),
            inflation_scale=float(recovery_inflation_scale),
            altitude_offset_m=float(recovery_altitude_offset_m),
        )
    phases.extend(build_recovery_phases(
        recovery_specs,
        model,
        max_time_s=1000.0,
        freeze_time_s=model.burn_out_s,
        recovery_dt_s=float(recovery_dt_s),
    ))

    result = run_phases(
        phases,
        rail_inclination_deg=rail_inclination_deg,
        rail_heading_deg=rail_heading_deg,
        rail_length_m=rail_length_m,
        dt_s=dt_s,
        environment=env,
    )
    # Light single-stage airframes can be stiff at coarse steps.  Retry with a
    # halved ascent step when the trajectory clearly diverged (non-finite or
    # implausible speed) before returning the result.
    phase_dt = float(dt_s)
    for _ in range(4):
        speed = float(result.max_speed)
        if np.isfinite(speed) and speed < 5000.0:
            break
        if phase_dt <= 0.001:
            break
        phase_dt = max(0.5 * phase_dt, 0.001)
        result = run_phases(
            phases,
            rail_inclination_deg=rail_inclination_deg,
            rail_heading_deg=rail_heading_deg,
            rail_length_m=rail_length_m,
            dt_s=phase_dt,
            environment=env,
        )
    return StagedFlightResult(
        stack_result=result,
        booster_result=result,
        sustainer_result=result,
        result=result,
        separation_time_s=float("nan"),
        separation_state=np.full(13, np.nan),
        stack_model=model,
        booster_model=model,
        sustainer_model=model,
        coast_model=model,
        single_stage=True,
    )


def simulate_staged_branches(
    ork_path,
    *,
    booster_stage=None,
    sustainer_stage=None,
    elevation_m=0.0,
    method="rasaero",
    separation="burnout",
    separation_time_s=None,
    separation_altitude_m=None,
    sustainer_ignition_delay_s=15.0,
    max_time_s=200.0,
    dt_s=0.005,
    rail_inclination_deg=85.0,
    rail_heading_deg=0.0,
    rail_length_m=5.0,
    booster_base_drag_area_m2=None,
    sustainer_base_drag_area_m2=None,
    local_skin_friction=None,
    drag_scale=1.0,
    drag_alpha_deg=0.0,
    k_roughness=None,
    cache=None,
    mass_scale=1.0,
    thrust_scale=1.0,
    cd_scale=1.0,
    cg_offset_m=0.0,
    fin_cant_deg=None,
    skin_friction_model=None,
    k_roughness_m=None,
    roll_model=None,
    roll_3d_factor=None,
    nozzle_exit_diameter_m=None,
    wind_u_offset_m_s=0.0,
    wind_v_offset_m_s=0.0,
    wind_profile=None,
    wind_profile_altitude_ref="agl",
    wind_profile_mode="offset",
    recovery_dt_s=0.05,
    recovery_cd_scale=1.0,
    recovery_lag_offset_s=0.0,
    recovery_inflation_scale=1.0,
    recovery_altitude_offset_m=0.0,
):
    """Fly the attached stack, then branch into booster and sustainer.

    The stack is the single authoritative state up to separation.  After
    separation, the booster and sustainer are integrated independently from
    the same state.  The flat forward face of the booster and the aft face of
    the sustainer receive exposed-base drag areas.
    """
    _require_ork_importer()
    ork_path = os.path.abspath(os.path.expanduser(str(ork_path)))
    count = int(ork_stage_count(ork_path))
    if count < 2:
        return simulate_single_stage(
            ork_path,
            elevation_m=elevation_m,
            method=method,
            max_time_s=max_time_s,
            dt_s=dt_s,
            rail_inclination_deg=rail_inclination_deg,
            rail_heading_deg=rail_heading_deg,
            rail_length_m=rail_length_m,
            local_skin_friction=local_skin_friction,
            drag_scale=drag_scale,
            drag_alpha_deg=drag_alpha_deg,
            k_roughness=k_roughness,
            cache=cache,
            mass_scale=mass_scale,
            thrust_scale=thrust_scale,
            cd_scale=cd_scale,
            cg_offset_m=cg_offset_m,
            fin_cant_deg=fin_cant_deg,
            skin_friction_model=skin_friction_model,
            k_roughness_m=k_roughness_m,
            roll_model=roll_model,
            roll_3d_factor=roll_3d_factor,
            nozzle_exit_diameter_m=nozzle_exit_diameter_m,
            wind_u_offset_m_s=wind_u_offset_m_s,
            wind_v_offset_m_s=wind_v_offset_m_s,
            wind_profile=wind_profile,
            wind_profile_altitude_ref=wind_profile_altitude_ref,
            wind_profile_mode=wind_profile_mode,
            recovery_dt_s=recovery_dt_s,
            recovery_cd_scale=recovery_cd_scale,
            recovery_lag_offset_s=recovery_lag_offset_s,
            recovery_inflation_scale=recovery_inflation_scale,
            recovery_altitude_offset_m=recovery_altitude_offset_m,
        )
    if sustainer_stage is None:
        sustainer_stage = 0
    if booster_stage is None:
        booster_stage = count - 1
    if cache is None:
        cache = default_cache()
    elif cache is False:
        cache = None

    effective_roughness = (
        k_roughness_m if k_roughness_m is not None else k_roughness
    )
    override_kwargs = dict(
        cg_offset_m=cg_offset_m,
        fin_cant_deg=fin_cant_deg,
        local_skin_friction=local_skin_friction,
        skin_friction_model=skin_friction_model,
        k_roughness_m=k_roughness_m,
        nozzle_exit_diameter_m=nozzle_exit_diameter_m,
    )
    full_config = _with_stage_overrides(
        load_openrocket_config(ork_path), **override_kwargs
    )
    booster_config = _with_stage_overrides(
        load_openrocket_config(ork_path, stage_filter=booster_stage),
        **override_kwargs,
    )
    sustainer_config = _with_stage_overrides(
        load_openrocket_config(ork_path, stage_filter=sustainer_stage),
        **override_kwargs,
    )
    stack_config = _full_stack_config(
        full_config, booster_config, sustainer_config
    )
    stack_env, stack_rocket, stack_model = _stage_model(
        stack_config, elevation_m, method, max_time_s,
        local_skin_friction=local_skin_friction,
        drag_scale=drag_scale, drag_alpha_deg=drag_alpha_deg,
        k_roughness=effective_roughness,
        roll_model=roll_model, roll_3d_factor=roll_3d_factor,
        nozzle_exit_diameter_m=nozzle_exit_diameter_m,
        fin_cant_deg=fin_cant_deg,
        cache=cache,
    )
    # Build the separated bodies exactly as RocketPy's two-stage path does:
    # booster with an open forward end and no motor, sustainer coast with the
    # installed motor represented as a point mass but no thrust.
    booster_after_config = dict(booster_config)
    booster_after_config["open_forward"] = True
    _booster_env, _booster_rocket, booster_after_model = _stage_model(
        booster_after_config, elevation_m, method, max_time_s,
        include_motor=False,
        local_skin_friction=local_skin_friction,
        drag_scale=drag_scale, drag_alpha_deg=drag_alpha_deg,
        k_roughness=effective_roughness,
        roll_model=roll_model, roll_3d_factor=roll_3d_factor,
        nozzle_exit_diameter_m=nozzle_exit_diameter_m,
        fin_cant_deg=fin_cant_deg,
        cache=cache,
    )
    coast_config = dict(sustainer_config)
    coast_config["suppress_parachutes"] = True
    coast_config["parachutes"] = []
    coast_config["parachutes_all"] = []
    coast_config["deployment"] = None
    coast_config = _with_point_mass(
        coast_config,
        _installed_motor_mass(sustainer_config),
        _motor_center_from_nose(sustainer_config),
    )
    _sustainer_env, _sustainer_rocket, sustainer_model = _stage_model(
        sustainer_config, elevation_m, method, max_time_s,
        local_skin_friction=local_skin_friction,
        drag_scale=drag_scale, drag_alpha_deg=drag_alpha_deg,
        k_roughness=effective_roughness,
        roll_model=roll_model, roll_3d_factor=roll_3d_factor,
        nozzle_exit_diameter_m=nozzle_exit_diameter_m,
        fin_cant_deg=fin_cant_deg,
        cache=cache,
    )
    _coast_env, _coast_rocket, coast_model = _stage_model(
        coast_config, elevation_m, method, max_time_s,
        include_motor=False,
        local_skin_friction=local_skin_friction,
        drag_scale=drag_scale, drag_alpha_deg=drag_alpha_deg,
        k_roughness=effective_roughness,
        roll_model=roll_model, roll_3d_factor=roll_3d_factor,
        nozzle_exit_diameter_m=nozzle_exit_diameter_m,
        fin_cant_deg=fin_cant_deg,
        cache=cache,
    )
    stack_model = _disperse_model(stack_model, mass_scale, thrust_scale, cd_scale)
    booster_after_model = _disperse_model(
        booster_after_model, mass_scale, thrust_scale, cd_scale
    )
    sustainer_model = _disperse_model(
        sustainer_model, mass_scale, thrust_scale, cd_scale
    )
    coast_model = _disperse_model(
        coast_model, mass_scale, thrust_scale, cd_scale
    )
    stack_model = _with_wind_offset(
        stack_model, wind_u_offset_m_s, wind_v_offset_m_s
    )
    booster_after_model = _with_wind_offset(
        booster_after_model, wind_u_offset_m_s, wind_v_offset_m_s
    )
    sustainer_model = _with_wind_offset(
        sustainer_model, wind_u_offset_m_s, wind_v_offset_m_s
    )
    stack_model = _with_wind_profile(
        _with_wind_offset(
            stack_model, wind_u_offset_m_s, wind_v_offset_m_s
        ),
        wind_profile, wind_profile_altitude_ref, wind_profile_mode,
    )
    booster_after_model = _with_wind_profile(
        _with_wind_offset(
            booster_after_model, wind_u_offset_m_s, wind_v_offset_m_s
        ),
        wind_profile, wind_profile_altitude_ref, wind_profile_mode,
    )
    sustainer_model = _with_wind_profile(
        _with_wind_offset(
            sustainer_model, wind_u_offset_m_s, wind_v_offset_m_s
        ),
        wind_profile, wind_profile_altitude_ref, wind_profile_mode,
    )
    coast_model = _with_wind_profile(
        _with_wind_offset(
            coast_model, wind_u_offset_m_s, wind_v_offset_m_s
        ),
        wind_profile, wind_profile_altitude_ref, wind_profile_mode,
    )
    if stack_env is None:
        stack_env = _environment_from_model(stack_model)

    booster = (
        getattr(stack_rocket.motor, "burn_out_time", None)
        if stack_rocket is not None else stack_model.burn_out_s
    )
    stack_duration = float(booster or max_time_s)
    if separation == "time" and separation_time_s is not None:
        stack_duration = float(separation_time_s)
    stack_phase = PhaseSpec(
        "attached stack",
        stack_model,
        max(stack_duration, 0.01),
        stop_at_altitude_m=(
            float(separation_altitude_m)
            if separation == "altitude" and separation_altitude_m is not None
            else None
        ),
    )
    stack_result = run_phases(
        [stack_phase],
        rail_inclination_deg=rail_inclination_deg,
        rail_heading_deg=rail_heading_deg,
        rail_length_m=rail_length_m,
        dt_s=dt_s,
        environment=stack_env,
    )
    separation_state = stack_result.states[-1].copy()
    separation_time = float(stack_result.t_final)

    # The booster model is built with RocketPy's ``open_forward`` flag, so
    # its power-off drag already includes the exposed forward face.  Only add
    # an explicit area if the caller requests extra drag.
    booster_area = (
        0.0 if booster_base_drag_area_m2 is None
        else float(booster_base_drag_area_m2)
    )
    sustainer_area = (
        _base_area(sustainer_config)
        if sustainer_base_drag_area_m2 is None else float(sustainer_base_drag_area_m2)
    )
    booster_phase = PhaseSpec(
        "booster",
        booster_after_model,
        max(float(max_time_s), 1.0),
        extra_drag_area_m2=booster_area,
        stop_at_ground=True,
    )
    booster_result = run_phases(
        [booster_phase],
        dt_s=dt_s,
        environment=stack_env,
        initial_state_y=separation_state,
        initial_time_offset=separation_time,
    )

    sustainer_phases = []
    if sustainer_ignition_delay_s > 0.0:
        sustainer_phases.append(PhaseSpec(
            "separation coast",
            coast_model,
            float(sustainer_ignition_delay_s),
            extra_drag_area_m2=0.0,
            stop_at_apogee=False,
        ))
    sustainer_phases.append(PhaseSpec(
        "sustainer",
        sustainer_model,
        float(max_time_s),
        stop_at_apogee=True,
    ))
    # Recovery: parachute descent after apogee, integrated with a coarser step.
    # Use a generous descent budget so the vehicle actually reaches the ground
    # even when the caller's ascent max_time is short.
    recovery_specs = parachute_specs(sustainer_config)
    if (
        float(recovery_cd_scale) != 1.0
        or float(recovery_lag_offset_s) != 0.0
        or float(recovery_inflation_scale) != 1.0
        or float(recovery_altitude_offset_m) != 0.0
    ):
        recovery_specs = disperse_parachutes(
            recovery_specs,
            cd_scale=float(recovery_cd_scale),
            lag_offset_s=float(recovery_lag_offset_s),
            inflation_scale=float(recovery_inflation_scale),
            altitude_offset_m=float(recovery_altitude_offset_m),
        )
    sustainer_recovery = build_recovery_phases(
        recovery_specs,
        sustainer_model,
        max_time_s=1000.0,
        freeze_time_s=sustainer_model.burn_out_s,
        recovery_dt_s=float(recovery_dt_s),
    )
    sustainer_phases.extend(sustainer_recovery)
    sustainer_result = run_phases(
        sustainer_phases,
        dt_s=dt_s,
        environment=stack_env,
        initial_state_y=separation_state,
        initial_time_offset=separation_time,
    )

    times = np.concatenate((stack_result.times, sustainer_result.times[1:]))
    states = np.vstack((stack_result.states, sustainer_result.states[1:]))
    primary = AscentResult(
        times, states, stack_model, rail_length_m=rail_length_m,
        environment=stack_env,
    )
    primary.phase_names = tuple(
        ["attached stack", *sustainer_result.phase_names]
    )
    primary.events = tuple(sustainer_result.events)
    return StagedFlightResult(
        stack_result=stack_result,
        booster_result=booster_result,
        sustainer_result=sustainer_result,
        result=primary,
        separation_time_s=separation_time,
        separation_state=separation_state,
        stack_model=stack_model,
        booster_model=booster_after_model,
        sustainer_model=sustainer_model,
        coast_model=coast_model,
    )
