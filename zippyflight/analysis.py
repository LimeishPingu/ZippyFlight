"""RocketPy-compatible data-analysis layer for ZippyFlight trajectories.

``FlightData`` exposes the common RocketPy ``Flight`` surface
(``apogee``, ``apogee_time``, ``max_speed``, ``max_mach_number``, ``z()``,
``speed()``, ``mach_number()``, ``dynamic_pressure()``, ``angle_of_attack()``,
``events``, ...) for compiled results, compressed flight datasets, and Monte
Carlo trace rows.  ``FlightData.analyze()`` adds the engineering checks used
by the RamSTARS GUIs: dynamic pressure, drag force, CNalpha, static margin,
pitch/yaw frequency, roll resonance, damping, and landing dispersion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import csv
import math
import os

import numpy as np

from .diagnostics import landing_fields, parse_trace
from .model import AscentModel
from .result import AscentResult

RAW_STATE_CHANNELS = (
    "x_m", "y_m", "z_m",
    "vx_m_s", "vy_m_s", "vz_m_s",
    "q0", "q1", "q2", "q3",
    "wx_rad_s", "wy_rad_s", "wz_rad_s",
)


def _interp(x, xp, fp):
    xp = np.asarray(xp, dtype=float)
    fp = np.asarray(fp, dtype=float)
    if fp.ndim > 1:
        fp = fp[:, 0]
    return np.interp(np.asarray(x, dtype=float), xp, fp)


def _qrot_inv(q0, q1, q2, q3, vx, vy, vz):
    tx = 2.0 * (-q2 * vz + q3 * vy)
    ty = 2.0 * (-q3 * vx + q1 * vz)
    tz = 2.0 * (-q1 * vy + q2 * vx)
    return (
        vx + q0 * tx + (-q2 * tz + q3 * ty),
        vy + q0 * ty + (-q3 * tx + q1 * tz),
        vz + q0 * tz + (-q1 * ty + q2 * tx),
    )


def _dedupe(times, states):
    times = np.asarray(times, dtype=float)
    states = np.asarray(states, dtype=float)
    if times.size <= 1:
        return times, states
    keep = np.concatenate(([True], np.diff(times) > 0.0))
    return times[keep], states[keep]


def _damping_ratio(times, amplitude, omega, start_s, end_s):
    times = np.asarray(times, dtype=float)
    amplitude = np.abs(np.asarray(amplitude, dtype=float))
    omega = np.asarray(omega, dtype=float)
    mask = (
        (times >= start_s) & (times <= end_s)
        & np.isfinite(amplitude) & np.isfinite(omega)
    )
    if np.count_nonzero(mask) < 12:
        return float("nan")
    tt = times[mask]
    aa = amplitude[mask]
    ww = omega[mask]
    peak = float(np.nanmax(aa))
    if not np.isfinite(peak) or peak <= 1e-4:
        return float("nan")
    valid = np.isfinite(aa)
    if np.count_nonzero(valid) < 6:
        return float("nan")
    filled = np.interp(np.arange(aa.size), np.flatnonzero(valid), aa[valid])
    peaks = np.where(
        (filled[1:-1] > filled[:-2]) & (filled[1:-1] >= filled[2:])
    )[0] + 1
    if peaks.size >= 2:
        first = float(filled[peaks[0]])
        last = float(filled[peaks[-1]])
        cycles = int(peaks.size - 1)
        if first > 0.0 and last > 0.0 and first / last > 1.0 + 1e-3:
            decrement = math.log(first / last) / cycles
            return float(
                decrement / math.sqrt(4.0 * math.pi ** 2 + decrement ** 2)
            )
    positive = aa > peak * 1e-6
    if np.count_nonzero(positive) >= 6:
        slope = np.polyfit(tt[positive], np.log(aa[positive]), 1)[0]
        frequency = float(np.nanmedian(ww))
        if frequency > 1e-6 and slope < 0.0:
            return float(-slope / frequency)
    return float("nan")


@dataclass
class FlightData:
    """RocketPy-style telemetry plus ZippyFlight analysis helpers."""

    times: np.ndarray
    states: np.ndarray
    model: AscentModel | None = None
    events: tuple = ()
    source: str = ""
    metadata: dict = field(default_factory=dict)
    reference_flight: object | None = field(default=None, repr=False)
    _result: AscentResult | None = field(default=None, repr=False)

    def __post_init__(self):
        self.times, self.states = _dedupe(self.times, self.states)
        if self.states.ndim != 2 or self.states.shape[1] < 13:
            raise ValueError("states must be an (n, 13) array")
        if self.model is not None:
            self._result = AscentResult(
                self.times, self.states, self.model
            )
            self._result.events = tuple(self.events or ())
        self.events = tuple(self.events or ())

    # ------------------------------------------------- RocketPy-style surface
    @property
    def time(self):
        return self.times

    @property
    def t_initial(self):
        return float(self.times[0]) if self.times.size else 0.0

    @property
    def t_final(self):
        return float(self.times[-1]) if self.times.size else 0.0

    @property
    def solution_array(self):
        return np.column_stack((self.times, self.states))

    @property
    def solution(self):
        return self.solution_array.tolist()

    @property
    def apogee(self):
        return float(np.nanmax(self.states[:, 2]))

    @property
    def apogee_agl(self):
        elevation = (
            self.model.launch_elevation_m
            if self.model is not None else self.states[0, 2]
        )
        return float(self.apogee - elevation)

    @property
    def apogee_time(self):
        z = self.states[:, 2]
        if not np.any(np.isfinite(z)):
            return float("nan")
        return float(self.times[int(np.nanargmax(z))])

    @property
    def apogee_state(self):
        z = self.states[:, 2]
        if not np.any(np.isfinite(z)):
            return np.full(self.states.shape[1], np.nan)
        return self.states[int(np.nanargmax(z))]

    @property
    def max_speed(self):
        values = np.linalg.norm(self.states[:, 3:6], axis=1)
        if not np.any(np.isfinite(values)):
            return float("nan")
        return float(np.nanmax(values))

    @property
    def max_mach_number(self):
        if (
            self.model is None
            and self.reference_flight is not None
            and hasattr(self.reference_flight, "max_mach_number")
        ):
            try:
                return float(self.reference_flight.max_mach_number)
            except (TypeError, ValueError):
                pass
        values = self.mach_number(self.times)
        if not np.any(np.isfinite(values)):
            return float("nan")
        return float(np.nanmax(values))

    @property
    def out_of_rail_time(self):
        if self.model is None:
            return float("nan")
        origin = self.states[0, :3]
        distance = np.linalg.norm(self.states[:, :3] - origin, axis=1)
        hits = np.flatnonzero(distance >= 5.0)
        return float(self.times[hits[0]]) if hits.size else self.t_final

    @property
    def out_of_rail_state(self):
        t = self.out_of_rail_time
        if not np.isfinite(t):
            return None
        index = np.searchsorted(self.times, t, side="right") - 1
        index = int(np.clip(index, 0, len(self.times) - 1))
        return self.states[index]

    def _at(self, values, t):
        if np.isscalar(t):
            return float(np.interp(float(t), self.times, values))
        return np.interp(np.asarray(t, dtype=float), self.times, values)

    def z(self, t=None):
        if t is None:
            return self.states[:, 2]
        return self._at(self.states[:, 2], t)

    def altitude(self, t=None):
        if t is None:
            return self.z()
        if self.model is None:
            return self.z(t)
        return self._at(
            self.states[:, 2] - self.model.launch_elevation_m, t
        )

    def speed(self, t=None):
        values = np.linalg.norm(self.states[:, 3:6], axis=1)
        if t is None:
            return values
        return self._at(values, t)

    def velocity(self, t=None):
        if t is None:
            return self.states[:, 3:6]
        return np.array([self._at(self.states[:, i], t) for i in range(3, 6)])

    def mach_number(self, t=None):
        if self.model is None:
            if (
                self.reference_flight is not None
                and hasattr(self.reference_flight, "mach_number")
            ):
                try:
                    return self.reference_flight.mach_number(
                        self.times if t is None else t
                    )
                except Exception:
                    pass
            return np.full_like(self.times, np.nan) if t is None else float("nan")
        z = self._at(self.states[:, 2], t if t is not None else self.times)
        speed = self._at(
            np.linalg.norm(self.states[:, 3:6], axis=1),
            t if t is not None else self.times,
        )
        sound = np.interp(z, self.model.z_grid_m, self.model.sound_speed_m_s)
        values = speed / np.maximum(sound, 1.0)
        return float(values) if np.isscalar(t) and t is not None else values

    def dynamic_pressure(self, t=None):
        if self.model is None:
            if (
                self.reference_flight is not None
                and hasattr(self.reference_flight, "dynamic_pressure")
            ):
                try:
                    return self.reference_flight.dynamic_pressure(
                        self.times if t is None else t
                    )
                except Exception:
                    pass
            return np.full_like(self.times, np.nan) if t is None else float("nan")
        z = self._at(self.states[:, 2], t if t is not None else self.times)
        speed = self._at(
            np.linalg.norm(self.states[:, 3:6], axis=1),
            t if t is not None else self.times,
        )
        rho = np.interp(z, self.model.z_grid_m, self.model.density_kg_m3)
        values = 0.5 * rho * speed * speed
        return float(values) if np.isscalar(t) and t is not None else values

    def angle_of_attack(self, t=None):
        if self.model is not None and self._result is not None:
            return self._result.angle_of_attack(
                self.times if t is None else t
            )
        if (
            self.reference_flight is not None
            and hasattr(self.reference_flight, "angle_of_attack")
        ):
            try:
                return self.reference_flight.angle_of_attack(
                    self.times if t is None else t
                )
            except Exception:
                pass
        q0, q1, q2, q3 = (
            self.states[:, 6], self.states[:, 7],
            self.states[:, 8], self.states[:, 9],
        )
        vx, vy, vz = (
            self.states[:, 3], self.states[:, 4], self.states[:, 5]
        )
        speed = np.sqrt(vx * vx + vy * vy + vz * vz)
        _, _, body_z = _qrot_inv(q0, q1, q2, q3, vx, vy, vz)
        alpha = np.degrees(
            np.arccos(np.clip(body_z / np.maximum(speed, 1e-9), -1, 1))
        )
        alpha = np.where(speed > 1e-9, alpha, 0.0)
        if t is None:
            return alpha
        return self._at(alpha, t)

    def acceleration(self, t=None):
        values = np.gradient(self.states[:, 3:6], self.times, axis=0)
        magnitude = np.linalg.norm(values, axis=1)
        if t is None:
            return magnitude
        return self._at(magnitude, t)

    @property
    def landing(self):
        if self.model is not None:
            return landing_fields(
                self._result, self.model.launch_elevation_m
            )
        # Model-less fallback (for RocketPy flights): treat the first state as
        # ground level and report the final displacement.
        z = self.states[:, 2]
        x0, y0 = self.states[0, 0], self.states[0, 1]
        x1, y1 = self.states[-1, 0], self.states[-1, 1]
        agl = float(z[-1] - z[0])
        return {
            "landing_x_m": float(x1 - x0),
            "landing_y_m": float(y1 - y0),
            "landing_z_m": float(z[-1]),
            "landing_agl_m": agl,
            "landing_time_s": float(self.times[-1]),
            "landing_downrange_m": float(np.hypot(x1 - x0, y1 - y0)),
            "landing_bearing_deg": float(
                np.degrees(np.arctan2(x1 - x0, y1 - y0)) % 360.0
            ),
            "landing_speed_m_s": float(
                np.linalg.norm(self.states[-1, 3:6])
            ),
            "landed": bool(abs(agl) <= 1.0),
        }

    @property
    def landed(self):
        return bool(self.landing.get("landed", False))

    @property
    def deployments(self):
        return tuple(
            event for event in self.events
            if isinstance(event, dict) and event.get("name") == "deployment"
        )

    # --------------------------------------------------------------- analysis
    def analyze(self, cmq_per_rad=None):
        """Return ``{"series", "summary", "events", "landing"}``."""
        times = self.times
        states = self.states
        speed = np.linalg.norm(states[:, 3:6], axis=1)
        z = states[:, 2]
        series = {
            "altitude_agl_m": (
                z - self.model.launch_elevation_m
                if self.model is not None else z
            ),
            "speed_m_s": speed,
            "vertical_speed_m_s": states[:, 5],
            "roll_rate_deg_s": np.degrees(states[:, 10]),
            "alpha_deg": self.angle_of_attack(),
        }
        summary = {
            "apogee_msl_m": self.apogee,
            "apogee_agl_m": self.apogee_agl,
            "apogee_time_s": self.apogee_time,
            "max_speed_m_s": self.max_speed,
            "max_mach": self.max_mach_number,
            "t_final_s": self.t_final,
        }
        if self.model is not None:
            mach = self.mach_number()
            qbar = self.dynamic_pressure()
            rho = np.interp(z, self.model.z_grid_m, self.model.density_kg_m3)
            mu = np.interp(
                z, self.model.z_grid_m, self.model.viscosity_kg_m_s
            )
            cnalpha = _interp(mach, self.model.mach_grid,
                              self.model.cna_per_rad)
            sm_cal = _interp(
                times, self.model.time_s, self.model.static_margin_time
            )
            sm_m = sm_cal * float(self.model.reference_diameter_m)
            mass = _interp(times, self.model.time_s, self.model.mass_kg)
            iyy = _interp(times, self.model.time_s, self.model.iyy_kgm2)
            powered = (
                (times >= self.model.burn_start_s)
                & (times <= self.model.burn_out_s)
            )
            cd = np.where(
                powered,
                _interp(mach, self.model.mach_grid,
                        self.model.cd_power_on),
                _interp(mach, self.model.mach_grid,
                        self.model.cd_power_off),
            )
            drag = qbar * float(self.model.reference_area_m2) * cd
            omega = np.sqrt(np.maximum(
                qbar * float(self.model.reference_area_m2)
                * cnalpha * np.maximum(sm_m, 0.0)
                / np.maximum(iyy, 1e-12),
                0.0,
            ))
            roll_res = np.full(times.shape, np.nan, dtype=float)
            q_floor = max(1000.0, 0.02 * float(np.nanmax(qbar)))
            mask = (qbar >= q_floor) & (omega > 1e-6)
            np.divide(
                np.abs(states[:, 10]), omega,
                out=roll_res, where=mask,
            )
            damping = _damping_ratio(
                times, np.hypot(states[:, 11], states[:, 12]), omega,
                float(self.model.burn_out_s) + 0.5,
                float(self.apogee_time),
            )
            series.update({
                "mach": mach,
                "dynamic_pressure_pa": qbar,
                "drag_force_n": drag,
                "cnalpha_per_rad": cnalpha,
                "static_margin_cal": sm_cal,
                "static_margin_m": sm_m,
                "pitch_freq_hz": omega / (2.0 * np.pi),
                "roll_resonance_ratio": roll_res,
                "reynolds": (
                    rho * speed * float(self.model.reference_diameter_m)
                    / np.maximum(mu, 1e-12)
                ),
            })
            summary.update({
                "max_dynamic_pressure_pa": float(np.nanmax(qbar)),
                "max_drag_force_n": float(np.nanmax(drag)),
                "peak_roll_resonance": (
                    float(np.nanmax(roll_res))
                    if np.any(np.isfinite(roll_res)) else float("nan")
                ),
                "damping_ratio_envelope": damping,
            })
            if cmq_per_rad is not None:
                cmq = _interp(mach, self.model.mach_grid, cmq_per_rad)
                diameter = float(self.model.reference_diameter_m)
                c_damp = (
                    -qbar * float(self.model.reference_area_m2)
                    * diameter * diameter * cmq
                    / (2.0 * np.maximum(speed, 1e-9))
                )
                stiffness = (
                    qbar * float(self.model.reference_area_m2)
                    * cnalpha * np.maximum(sm_m, 0.0)
                )
                denom = 2.0 * np.sqrt(np.maximum(stiffness * iyy, 0.0))
                model_damping = np.full(times.shape, np.nan)
                np.divide(
                    c_damp, denom, out=model_damping,
                    where=denom > 1e-9,
                )
                series["damping_ratio_model"] = model_damping
                coast = (
                    (times >= self.model.burn_out_s)
                    & (times <= self.apogee_time)
                )
                if np.any(coast):
                    summary["damping_ratio_cmq"] = float(
                        np.nanmedian(model_damping[coast])
                    )
        summary.update(self.landing)
        if self.model is None and self.reference_flight is not None:
            try:
                mach = self.mach_number()
                qbar = self.dynamic_pressure()
                if np.any(np.isfinite(mach)):
                    series["mach"] = mach
                    summary["max_mach"] = self.max_mach_number
                if np.any(np.isfinite(qbar)):
                    series["dynamic_pressure_pa"] = qbar
                    summary["max_dynamic_pressure_pa"] = float(
                        np.nanmax(qbar)
                    )
            except Exception:
                pass
        return {
            "series": series,
            "summary": summary,
            "events": self.events,
            "landing": self.landing,
        }

    def as_rocketpy(self):
        """Return this object as the RocketPy-compatible facade."""
        return self


def from_result(result, model=None, source="", metadata=None):
    """Build a :class:`FlightData` from a compiled result."""
    if hasattr(result, "result") and hasattr(result.result, "states"):
        result = result.result
    if not hasattr(result, "states"):
        raise ValueError("result must expose times/states")
    result_model = model or getattr(result, "model", None)
    return FlightData(
        times=result.times,
        states=result.states,
        model=result_model,
        events=getattr(result, "events", ()),
        source=source,
        metadata=dict(metadata or {}),
    )


def from_compiled_flight(flight, source=""):
    """Build a :class:`FlightData` from ``CompiledFlight``."""
    return from_result(
        flight.result,
        model=getattr(flight, "model", None),
        source=source or "compiled-flight",
        metadata={"phase_names": getattr(flight, "phase_names", ())},
    )


def from_dataset(path, run_index=0, model=None):
    """Build a :class:`FlightData` from a compressed ``.npz`` dataset."""
    from .flight_dataset import read_dataset

    block, times, channels = read_dataset(path)
    names = list(channels)
    missing = [name for name in RAW_STATE_CHANNELS if name not in names]
    if missing:
        raise ValueError(
            "dataset needs raw state channels; missing "
            + ", ".join(missing)
        )
    if block.ndim == 2:
        values = block
        run_index = 0
    else:
        run_index = int(np.clip(run_index, 0, block.shape[0] - 1))
        values = block[run_index]
    columns = [names.index(name) for name in RAW_STATE_CHANNELS]
    states = np.asarray(values[:, columns], dtype=float)
    return FlightData(
        times=times,
        states=states,
        model=model,
        source=str(path),
        metadata={"run_index": run_index, "channels": names},
    )


def from_monte_carlo_csv(path, run_index=0, model=None):
    """Build a :class:`FlightData` from a Monte Carlo trace CSV row."""
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    candidates = []
    for row in rows:
        points = parse_trace(row.get("trace"))
        times = []
        states = []
        for point in points:
            if len(point) < 3 or not isinstance(point[2], (list, tuple)):
                continue
            if len(point[2]) < 13:
                continue
            times.append(float(point[0]))
            states.append([float(value) for value in point[2]])
        if len(times) >= 2:
            candidates.append((times, states, row))
    if not candidates:
        raise ValueError("CSV has no full-state trace rows")
    index = int(np.clip(run_index, 0, len(candidates) - 1))
    times, states, row = candidates[index]
    data = FlightData(
        times=times,
        states=states,
        model=model,
        source=f"{path}",
        metadata={"run_index": index, "run": dict(row)},
    )
    return data


def from_rocketpy(flight, source="rocketpy"):
    """Wrap a RocketPy ``Flight`` in the analysis layer."""
    array = np.asarray(getattr(flight, "solution_array", None))
    if array is None or array.ndim != 2 or array.shape[1] < 14:
        raise ValueError("RocketPy flight has no solution_array")
    return FlightData(
        times=array[:, 0],
        states=array[:, 1:14],
        model=None,
        events=tuple(getattr(flight, "events", ()) or ()),
        source=source,
        reference_flight=flight,
    )


__all__ = [
    "FlightData",
    "from_compiled_flight",
    "from_dataset",
    "from_monte_carlo_csv",
    "from_result",
    "from_rocketpy",
]
