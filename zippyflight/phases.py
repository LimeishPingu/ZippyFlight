"""Phase/event manager for the specialized ascent kernel.

The manager supports consecutive flight phases with independent models,
airbrake settings, and recovery drag.  Stage logic can be represented by
supplying the booster model for the first phase and the sustainer model for the
next; the state vector is continuous across the transition.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .kernel import integrate_rk4
from .model import AscentModel
from .result import AscentResult
from .run import initial_state


@dataclass
class PhaseSpec:
    name: str
    model: AscentModel
    duration_s: float
    extra_drag_area_m2: float = 0.0
    airbrake_max_area_m2: float = 0.0
    airbrake_target_apogee_m: float = 0.0
    airbrake_gain: float = 0.0
    airbrake_min_mach: float = 0.5
    stop_at_apogee: bool = False
    stop_at_ground: bool = False
    stop_at_altitude_m: float | None = None
    descent_trigger: bool = False
    dt_s: float | None = None
    three_dof: bool = False


@dataclass
class PhaseTrace:
    phases: list[PhaseSpec] = field(default_factory=list)
    times: np.ndarray = field(default_factory=lambda: np.array([]))
    states: np.ndarray = field(default_factory=lambda: np.empty((0, 13)))


@dataclass
class ParachuteSpec:
    """A recovery device with RocketPy/OpenRocket-style trigger semantics."""

    name: str
    cd_s: float
    trigger: str | float = "apogee"
    lag_s: float = 0.0
    inflation_s: float = 0.0
    body_drag_cds_m2: float = 0.0


def _interpolate_event(times, states, idx, fraction):
    fraction = float(np.clip(fraction, 0.0, 1.0))
    event_time = float(
        times[idx - 1] + fraction * (times[idx] - times[idx - 1])
    )
    event_state = (
        states[idx - 1] + fraction * (states[idx] - states[idx - 1])
    )
    times = np.concatenate((times[:idx], [event_time]))
    states = np.vstack((states[:idx], event_state[None, :]))
    return times, states, event_time, event_state


def _truncate_apogee(times, states):
    if len(times) < 2:
        return times, states, None, None
    vz = states[:, 5]
    for idx in range(1, len(times)):
        if vz[idx - 1] > 0.0 and vz[idx] <= 0.0:
            frac = vz[idx - 1] / max(vz[idx - 1] - vz[idx], 1e-12)
            return _interpolate_event(times, states, idx, frac)
    idx = int(np.argmax(states[:, 2]))
    return times[:idx + 1], states[:idx + 1], float(times[idx]), states[idx]


def _truncate_altitude(times, states, target, descent=False):
    if len(times) < 2:
        return times, states, None, None
    z = states[:, 2]
    # A descent phase whose target is already above the current state (for
    # example a main chute armed above a low apogee) is satisfied immediately
    # so the following parachute phase can open instead of falling through
    # the ground.
    if descent and z[0] <= target:
        return times[:1], states[:1], float(times[0]), states[0]
    for idx in range(1, len(times)):
        if (z[idx - 1] - target) * (z[idx] - target) <= 0.0:
            dz = z[idx] - z[idx - 1]
            frac = 0.0 if abs(dz) < 1e-12 else (target - z[idx - 1]) / dz
            return _interpolate_event(times, states, idx, frac)
    return times, states, None, None


def _truncate_ground(times, states, ground):
    if len(times) < 2:
        return times, states, None, None
    z = states[:, 2]
    hits = np.flatnonzero(z <= ground)
    if not hits.size:
        return times, states, None, None
    idx = int(hits[0])
    if idx == 0:
        return times[:1], states[:1], float(times[0]), states[0]
    dz = z[idx] - z[idx - 1]
    frac = (ground - z[idx - 1]) / dz if abs(dz) > 1e-12 else 1.0
    return _interpolate_event(times, states, idx, frac)


def parachute_specs(config, stage=None):
    """Convert the project recovery configuration into recovery devices."""
    try:
        from recovery import effective_parachutes
        chutes = effective_parachutes(config, stage=stage)
    except Exception:
        chutes = list(config.get("parachutes") or [])
    specs = []
    for chute in chutes:
        cd_s = float(chute.get("cd_s", 0.0) or 0.0)
        if cd_s <= 0.0:
            continue
        trigger = chute.get("trigger", "apogee")
        if not isinstance(trigger, str):
            trigger = float(trigger)
        specs.append(ParachuteSpec(
            name=str(chute.get("name", "Parachute")),
            cd_s=cd_s,
            trigger=trigger,
            lag_s=max(float(chute.get("lag", 0.0) or 0.0), 0.0),
            inflation_s=max(
                float(chute.get("inflation_time_s", 0.0) or 0.0), 0.0
            ),
            body_drag_cds_m2=max(
                float(chute.get("body_drag_cds_m2", 0.0) or 0.0), 0.0
            ),
        ))
    return specs


def disperse_parachutes(
    parachutes,
    *,
    cd_scale=1.0,
    lag_offset_s=0.0,
    inflation_scale=1.0,
    altitude_offset_m=0.0,
    min_altitude_m=10.0,
):
    """Apply recovery-dispersion factors to parachute specifications.

    ``cd_scale`` and ``inflation_scale`` are multiplicative; ``lag_offset_s``
    and ``altitude_offset_m`` are additive.  Numeric altitude triggers (for
    example a 300 m main deployment) are shifted and kept above
    ``min_altitude_m``.
    """
    specs = []
    for spec in parachutes:
        trigger = spec.trigger
        if not isinstance(trigger, str):
            trigger = max(
                float(trigger) + float(altitude_offset_m),
                float(min_altitude_m),
            )
        specs.append(replace(
            spec,
            cd_s=max(float(spec.cd_s) * float(cd_scale), 0.0),
            lag_s=max(float(spec.lag_s) + float(lag_offset_s), 0.0),
            inflation_s=max(
                float(spec.inflation_s) * float(inflation_scale), 0.0
            ),
            trigger=trigger,
        ))
    return specs


def _freeze_recovery_model(model, time_s):
    """Freeze mass/inertia and remove motor/jet terms for recovery."""
    t_ref = float(np.clip(time_s, model.time_s[0], model.time_s[-1]))
    mass = float(np.interp(t_ref, model.time_s, model.mass_kg))
    cg = float(np.interp(t_ref, model.time_s, model.cg_m))
    ixx = float(np.interp(t_ref, model.time_s, model.ixx_kgm2))
    iyy = float(np.interp(t_ref, model.time_s, model.iyy_kgm2))
    izz = float(np.interp(t_ref, model.time_s, model.izz_kgm2))
    zeros = np.zeros_like(model.time_s)
    return replace(
        model,
        mass_kg=np.full_like(model.mass_kg, mass),
        cg_m=np.full_like(model.cg_m, cg),
        ixx_kgm2=np.full_like(model.ixx_kgm2, ixx),
        iyy_kgm2=np.full_like(model.iyy_kgm2, iyy),
        izz_kgm2=np.full_like(model.izz_kgm2, izz),
        dry_mass_kg=mass,
        motor_ixx_kgm2=zeros.copy(),
        motor_izz_kgm2=zeros.copy(),
        motor_ixx_dot_kgm2_s=zeros.copy(),
        motor_izz_dot_kgm2_s=zeros.copy(),
        propellant_mass_kg=zeros.copy(),
        mass_flow_rate_kg_s=zeros.copy(),
        thrust_n=zeros.copy(),
        burn_start_s=0.0,
        burn_out_s=0.0,
    )


def build_recovery_phases(
    parachutes,
    model,
    *,
    max_time_s=1000.0,
    inflation_steps=4,
    freeze_time_s=None,
    recovery_dt_s=None,
    deployment_dt_s=0.01,
    deployment_hold_s=1.0,
    three_dof=True,
):
    """Build event-driven recovery phases from parachute specifications.

    The caller should append these phases after an apogee-terminated ascent
    phase.  Numeric triggers are treated as altitude AGL crossings during
    descent.  Inflation is represented by a short sequence of drag-area ramps.
    ``recovery_dt_s``, when given, overrides the integration step for the slow
    descent phases.  A short ``deployment_hold_s`` window is integrated with
    ``deployment_dt_s`` so a high-speed parachute opening does not destabilize
    the coarse descent step.  ``three_dof`` runs the descent as a point-mass
    model so it stays stable at large recovery steps.
    """
    if not parachutes:
        return []
    if freeze_time_s is None:
        freeze_time_s = float(model.burn_out_s)
    if freeze_time_s > 0.0:
        model = _freeze_recovery_model(model, float(freeze_time_s))
    specs = list(parachutes)
    fine_dt = (
        None if recovery_dt_s is None else min(
            float(recovery_dt_s), float(deployment_dt_s)
        )
    )

    def trigger_value(spec):
        if isinstance(spec.trigger, str):
            return None if spec.trigger.lower() == "apogee" else float(
                spec.trigger
            )
        return float(spec.trigger)

    specs.sort(key=lambda s: (
        0 if trigger_value(s) is None else 1,
        -(trigger_value(s) or 0.0),
    ))
    phases = []
    last_stop_altitude = None
    for i, spec in enumerate(specs):
        target = trigger_value(spec)
        if target is not None and (
            last_stop_altitude is None
            or abs(float(target) - last_stop_altitude) > 1e-6
        ):
            phases.append(PhaseSpec(
                f"descent to {target:.0f} m",
                model,
                float(max_time_s),
                extra_drag_area_m2=spec.body_drag_cds_m2,
                stop_at_altitude_m=float(target),
                stop_at_ground=True,
                descent_trigger=True,
            ))
        if spec.lag_s > 0.0:
            phases.append(PhaseSpec(
                f"{spec.name} lag",
                model,
                float(spec.lag_s),
                extra_drag_area_m2=spec.body_drag_cds_m2,
            ))
        next_target = None
        if i + 1 < len(specs):
            next_target = trigger_value(specs[i + 1])
        final_stop = next_target is None
        ramp_count = max(int(inflation_steps), 1)
        if spec.inflation_s > 0.0:
            for k in range(1, ramp_count + 1):
                fraction = float(k) / float(ramp_count)
                phases.append(PhaseSpec(
                    f"{spec.name} inflation {k}/{ramp_count}",
                    model,
                    float(spec.inflation_s) / float(ramp_count),
                    extra_drag_area_m2=(
                        spec.body_drag_cds_m2 + fraction * spec.cd_s
                    ),
                    stop_at_ground=final_stop and k == ramp_count,
                    dt_s=fine_dt,
                ))
        else:
            if float(deployment_hold_s) > 0.0:
                phases.append(PhaseSpec(
                    f"{spec.name} deployment",
                    model,
                    float(deployment_hold_s),
                    extra_drag_area_m2=spec.body_drag_cds_m2 + spec.cd_s,
                    stop_at_altitude_m=(
                        None if final_stop else float(next_target)
                    ),
                    stop_at_ground=final_stop,
                    dt_s=fine_dt,
                ))
            phases.append(PhaseSpec(
                f"{spec.name} recovery",
                model,
                float(max_time_s),
                extra_drag_area_m2=spec.body_drag_cds_m2 + spec.cd_s,
                stop_at_altitude_m=(
                    None if final_stop else float(next_target)
                ),
                stop_at_ground=final_stop,
            ))
        if spec.inflation_s > 0.0:
            phases.append(PhaseSpec(
                f"{spec.name} recovery",
                model,
                float(max_time_s),
                extra_drag_area_m2=spec.body_drag_cds_m2 + spec.cd_s,
                stop_at_altitude_m=(
                    None if final_stop else float(next_target)
                ),
                stop_at_ground=final_stop,
            ))
        last_stop_altitude = None if final_stop else next_target
    phases = [replace(p, three_dof=bool(three_dof)) for p in phases]
    if recovery_dt_s is not None:
        phases = [
            p if p.dt_s is not None else replace(
                p, dt_s=float(recovery_dt_s)
            )
            for p in phases
        ]
    return phases


def _integrate_phase(y0, phase, dt, rail_length_m=0.0):
    m = phase.model
    airbrake_params = np.array([
        float(phase.airbrake_max_area_m2),
        float(phase.airbrake_target_apogee_m),
        float(phase.airbrake_gain),
        float(phase.airbrake_min_mach),
        float(m.launch_elevation_m),
    ], dtype=float)
    return integrate_rk4(
        y0, float(phase.duration_s), float(dt),
        m.time_s, m.mass_kg, m.ixx_kgm2, m.iyy_kgm2, m.izz_kgm2,
        m.dry_mass_kg, m.dry_ixx_kgm2, m.dry_izz_kgm2,
        m.motor_ixx_kgm2, m.motor_izz_kgm2,
        m.motor_ixx_dot_kgm2_s, m.motor_izz_dot_kgm2_s,
        m.propellant_mass_kg, m.mass_flow_rate_kg_s,
        m.jet_b_m, m.jet_c_m, m.nozzle_radius_m,
        m.thrust_n, m.burn_start_s, m.burn_out_s,
        m.reference_pressure_pa, m.nozzle_area_m2,
        m.z_grid_m, m.density_kg_m3, m.pressure_pa,
        m.sound_speed_m_s, m.gravity_m_s2,
        m.wind_x_m_s, m.wind_y_m_s,
        m.mach_grid, m.cna_per_rad, m.cp_from_nose_m,
        m.alpha_grid_deg, m.alpha_mach_grid, m.cna_grid, m.cp_grid,
        m.cd_power_on, m.cd_power_off,
        m.drag_mach_grid, m.drag_log_reynolds,
        m.cd_power_on_7d, m.cd_power_off_7d,
        m.reference_diameter_m, m.viscosity_kg_m_s,
        m.reference_area_m2,
        m.total_length_m, m.cdm_from_tail_m,
        airbrake_params, float(phase.extra_drag_area_m2),
        *m.fin_loads.kernel_args(),
        m.generalized,
        float(rail_length_m),
        float(m.launch_elevation_m),
        bool(getattr(phase, "three_dof", False)),
    )


def run_phases(
    phases,
    *,
    rail_inclination_deg=90.0,
    rail_heading_deg=0.0,
    rail_length_m=5.0,
    dt_s=0.005,
    environment=None,
    initial_state_y=None,
    initial_time_offset=0.0,
):
    """Run consecutive phases and return a merged RocketPy-like result.

    ``initial_state_y`` and ``initial_time_offset`` allow a branch (for
    example the booster after separation) to start from a supplied state.
    """
    if not phases:
        raise ValueError("At least one phase is required.")
    first = phases[0]
    y0 = (
        initial_state(first.model, rail_inclination_deg, rail_heading_deg)
        if initial_state_y is None else np.asarray(initial_state_y, dtype=float).copy()
    )
    all_t = []
    all_y = []
    events = []
    offset = float(initial_time_offset)
    first_phase = initial_state_y is None

    for phase in phases:
        phase_rail_length = rail_length_m if first_phase else 0.0
        phase_dt = (
            float(phase.dt_s)
            if getattr(phase, "dt_s", None) is not None else float(dt_s)
        )
        # Record the opening of each parachute at the phase boundary so the
        # event stream makes the drogue/main deployment explicit.
        if phase.name.endswith(" deployment"):
            events.append({
                "name": "deployment",
                "phase": phase.name,
                "time": float(offset),
                "state": np.asarray(y0, dtype=float).copy(),
            })
        times, states = _integrate_phase(
            y0, phase, phase_dt, rail_length_m=phase_rail_length
        )
        first_phase = False
        if len(times) == 0:
            break
        event_name = None
        event_time = None
        event_state = None

        # Root-crossing events are interpolated between the last two RK4
        # samples instead of being truncated at the next coarse sample.
        if phase.stop_at_apogee:
            times, states, event_time, event_state = _truncate_apogee(
                times, states
            )
            event_name = "apogee"
        if phase.stop_at_altitude_m is not None:
            target = phase.model.launch_elevation_m + float(
                phase.stop_at_altitude_m
            )
            times, states, event_time, event_state = _truncate_altitude(
                times, states, target,
                descent=bool(getattr(phase, "descent_trigger", False)),
            )
            if event_time is not None:
                event_name = "altitude"
        if phase.stop_at_ground:
            ground = phase.model.launch_elevation_m
            times, states, event_time, event_state = _truncate_ground(
                times, states, ground
            )
            if event_time is not None:
                event_name = "ground"

        all_t.append(times + offset)
        all_y.append(states)
        if event_name is not None and event_time is not None:
            events.append({
                "name": event_name,
                "phase": phase.name,
                "time": float(event_time + offset),
                "state": np.asarray(event_state, dtype=float),
            })
        offset = float(times[-1] + offset)
        y0 = states[-1].copy()
        if phase.stop_at_apogee or (
            phase.stop_at_ground
            and states[-1, 2] <= phase.model.launch_elevation_m
        ):
            # In a staged vehicle, apogee ends the ascent phase; the caller
            # supplies the next phase (for example recovery).
            continue

    times = np.concatenate(all_t) if all_t else np.array([0.0])
    states = np.vstack(all_y) if all_y else np.zeros((1, 13))
    result = AscentResult(
        times, states, first.model, rail_length_m=rail_length_m,
        environment=environment,
    )
    result.phase_names = tuple(phase.name for phase in phases)
    result.events = tuple(events)
    return result
