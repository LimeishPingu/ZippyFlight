"""RocketPy-style facade for the ZippyFlight ascent engine."""

from __future__ import annotations

import numpy as np

from .diagnostics import landing_fields
from .model import AscentModel
from .phases import (
    ParachuteSpec,
    PhaseSpec,
    build_recovery_phases,
    run_phases,
)
from .run import find_aero_surface, initial_state


def _parachute_specs(parachutes):
    """Accept ``ParachuteSpec`` objects or plain mappings."""
    specs = []
    for item in parachutes or []:
        if isinstance(item, ParachuteSpec):
            specs.append(item)
            continue
        if isinstance(item, dict):
            specs.append(ParachuteSpec(
                name=str(item.get("name", "Parachute")),
                cd_s=float(item.get("cd_s", 0.0) or 0.0),
                trigger=item.get("trigger", "apogee"),
                lag_s=max(float(item.get("lag", 0.0) or 0.0), 0.0),
                inflation_s=max(
                    float(item.get("inflation_time_s", 0.0) or 0.0),
                    0.0,
                ),
                body_drag_cds_m2=max(
                    float(item.get("body_drag_cds_m2", 0.0) or 0.0),
                    0.0,
                ),
            ))
    return specs


class CompiledFlight:
    """A small RocketPy ``Flight``-compatible facade.

    This intentionally exposes the commonly used ascent-flight surface rather
    than pretending to be a complete RocketPy replacement.  The constructor
    accepts RocketPy ``rocket`` and ``environment`` objects, including the
    synthetic RamSTARS aero surface when present.

    The engine itself is the compiled 13-state ZippyFlight kernel.
    """

    def __init__(
        self,
        rocket,
        environment,
        rail_length=5.0,
        inclination=90.0,
        heading=0.0,
        initial_solution=None,
        max_time=200.0,
        dt=0.005,
        verbose=False,
        aero_surface=None,
        parachutes=None,
        recovery_dt=0.05,
        three_dof=True,
        **kwargs,
    ):
        self.rocket = rocket
        self.env = environment
        self.rail_length = float(rail_length)
        self.inclination = float(inclination)
        self.heading = float(heading)
        self.max_time = float(max_time)
        self.dt = float(dt)
        self.verbose = bool(verbose)
        self.kwargs = dict(kwargs)

        if initial_solution is not None:
            values = np.asarray(initial_solution, dtype=float)
            if values.size == 14:
                offset = float(values[0])
                y0 = values[1:14].copy()
            elif values.size == 13:
                offset = 0.0
                y0 = values.copy()
            else:
                raise ValueError(
                    "initial_solution must contain 13 states or time + 13 states"
                )
            state = y0
        else:
            offset = 0.0
            state = None

        if aero_surface is None:
            aero_surface = find_aero_surface(rocket)
        self.aero_surface = aero_surface

        # The model is intentionally built with a dense burn window.  The
        # facade's max_time is a flight limit, not the mass/thrust table span.
        self.model = AscentModel.from_rocketpy(
            environment,
            rocket,
            aero_surface,
            time_end_s=self.max_time,
        )

        if state is None:
            state = initial_state(
                self.model,
                inclination_deg=self.inclination,
                heading_deg=self.heading,
            )

        phase = PhaseSpec(
            "flight",
            self.model,
            self.max_time,
            stop_at_apogee=bool(parachutes),
            stop_at_ground=False,
        )
        phases = [phase]
        if parachutes:
            phases.extend(build_recovery_phases(
                _parachute_specs(parachutes),
                self.model,
                max_time_s=max(self.max_time, 1000.0),
                freeze_time_s=self.model.burn_out_s,
                recovery_dt_s=float(recovery_dt),
                three_dof=bool(three_dof),
            ))
        self.result = run_phases(
            phases,
            rail_inclination_deg=self.inclination,
            rail_heading_deg=self.heading,
            rail_length_m=self.rail_length,
            dt_s=self.dt,
            environment=environment,
            initial_state_y=state,
            initial_time_offset=offset,
        )
        self.t_initial = float(offset)
        self.events = self.result.events
        self.phase_names = getattr(self.result, "phase_names", ())
        self.landing = landing_fields(
            self.result, self.model.launch_elevation_m
        )

    def __getattr__(self, name):
        # Delegate telemetry helpers such as z(), speed(), mach_number(),
        # dynamic_pressure(), angle_of_attack(), and solution_array.
        return getattr(self.result, name)

    @property
    def time(self):
        return self.result.time

    @property
    def solution(self):
        return self.result.solution

    @property
    def solution_array(self):
        return self.result.solution_array

    @property
    def t_final(self):
        return self.result.t_final

    @property
    def apogee(self):
        # RocketPy's Flight.apogee is above mean sea level.
        return float(self.result.apogee + self.model.launch_elevation_m)

    @property
    def apogee_time(self):
        return self.result.apogee_time

    @property
    def apogee_state(self):
        return self.result.apogee_state

    @property
    def max_speed(self):
        return self.result.max_speed

    @property
    def max_mach_number(self):
        return self.result.max_mach_number

    @property
    def out_of_rail_time(self):
        return self.result.out_of_rail_time

    @property
    def out_of_rail_state(self):
        return self.result.out_of_rail_state

    @property
    def altitude(self):
        return self.result.altitude

    @property
    def apogee_agl(self):
        return float(self.result.apogee)

    @property
    def landed(self):
        return bool(self.landing.get("landed", False))

    @property
    def landing_time(self):
        return self.landing.get("landing_time_s")

    @property
    def landing_agl(self):
        return self.landing.get("landing_agl_m")

    @property
    def landing_x(self):
        return self.landing.get("landing_x_m")

    @property
    def landing_y(self):
        return self.landing.get("landing_y_m")

    @property
    def landing_z(self):
        return self.landing.get("landing_z_m")

    @property
    def landing_downrange(self):
        return self.landing.get("landing_downrange_m")

    @property
    def landing_bearing(self):
        return self.landing.get("landing_bearing_deg")

    @property
    def landing_speed(self):
        return self.landing.get("landing_speed_m_s")

    @property
    def deployments(self):
        return tuple(
            event for event in (self.events or ())
            if isinstance(event, dict)
            and event.get("name") == "deployment"
        )

    @property
    def R1(self):
        return None

    @property
    def R2(self):
        return None

    @property
    def R3(self):
        return None
