"""RocketPy-compatible telemetry adapter for the compiled ascent kernel."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import AscentModel


def _qrot(q0, q1, q2, q3, vx, vy, vz):
    tx = 2.0 * (q2 * vz - q3 * vy)
    ty = 2.0 * (q3 * vx - q1 * vz)
    tz = 2.0 * (q1 * vy - q2 * vx)
    return (
        vx + q0 * tx + (q2 * tz - q3 * ty),
        vy + q0 * ty + (q3 * tx - q1 * tz),
        vz + q0 * tz + (q1 * ty - q2 * tx),
    )


def _qrot_inv(q0, q1, q2, q3, vx, vy, vz):
    tx = 2.0 * (-q2 * vz + q3 * vy)
    ty = 2.0 * (-q3 * vx + q1 * vz)
    tz = 2.0 * (-q1 * vy + q2 * vx)
    return (
        vx + q0 * tx + (-q2 * tz + q3 * ty),
        vy + q0 * ty + (-q3 * tx + q1 * tz),
        vz + q0 * tz + (-q1 * ty + q2 * tx),
    )


@dataclass
class RocketStateAdapter:
    model: AscentModel

    def center_of_mass(self, t):
        value = np.interp(t, self.model.time_s, self.model.cg_m)
        return float(value) if np.isscalar(t) else value

    def cp_position(self, mach):
        value = np.interp(mach, self.model.mach_grid, self.model.cp_position_mach)
        return float(value) if np.isscalar(mach) else value


class AscentResult:
    """Subset of the RocketPy ``Flight`` interface used by RamSTARS telemetry."""

    def __init__(
        self, times, states, model: AscentModel, rail_length_m=5.0,
        environment=None,
    ):
        self.env = environment
        self.times = np.asarray(times, dtype=float)
        self.states = np.asarray(states, dtype=float)
        self.model = model
        self.rail_length_m = float(rail_length_m)
        self.t_initial = 0.0
        self.t_final = float(self.times[-1]) if len(self.times) else 0.0
        self.rocket = RocketStateAdapter(model)
        self.events = ()
        self.solution_array = np.column_stack((self.times, self.states))
        self.solution = self.solution_array.tolist()

        z = self.states[:, 2]
        idx = int(np.argmax(z)) if len(z) else 0
        self.apogee_state = self.states[idx].copy() if len(z) else np.zeros(13)
        self.apogee_time = float(self.times[idx]) if len(z) else 0.0
        self.apogee = float(z[idx] - model.launch_elevation_m) if len(z) else 0.0
        self.max_speed = float(np.max(np.linalg.norm(self.states[:, 3:6], axis=1)))
        self.max_mach_number = float(np.max(self.mach_number(self.times)))
        self.out_of_rail_time = self._out_of_rail_time()
        self.out_of_rail_state = self._state_at(self.out_of_rail_time)

    def _state_at(self, t):
        idx = int(np.searchsorted(self.times, t, side="right") - 1)
        idx = max(0, min(idx, len(self.states) - 1))
        return self.states[idx]

    def _out_of_rail_time(self):
        if len(self.times) == 0:
            return 0.0
        origin = self.states[0, :3]
        distance = np.linalg.norm(self.states[:, :3] - origin, axis=1)
        hits = np.flatnonzero(distance >= self.rail_length_m)
        if not hits.size:
            return float(self.times[-1])
        idx = int(hits[0])
        if idx == 0:
            return float(self.times[0])
        d0, d1 = distance[idx - 1], distance[idx]
        frac = (
            (self.rail_length_m - d0) / (d1 - d0)
            if abs(d1 - d0) > 1e-12 else 1.0
        )
        return float(self.times[idx - 1] + frac * (
            self.times[idx] - self.times[idx - 1]
        ))

    def _at(self, values, t):
        if np.isscalar(t):
            return float(np.interp(float(t), self.times, values))
        return np.interp(np.asarray(t, dtype=float), self.times, values)

    def z(self, t=None):
        if t is None:
            return self.states[:, 2]
        return self._at(self.states[:, 2], t)

    @property
    def time(self):
        return self.times

    def altitude(self, t):
        return self._at(self.states[:, 2] - self.model.launch_elevation_m, t)

    def speed(self, t):
        v = np.linalg.norm(self.states[:, 3:6], axis=1)
        return self._at(v, t)

    def w3(self, t):
        return self._at(self.states[:, 12], t)

    def acceleration(self, t):
        if len(self.times) < 3:
            return 0.0
        vel = self.states[:, 3:6]
        acc = np.gradient(vel, self.times, axis=0)
        mag = np.linalg.norm(acc, axis=1)
        return self._at(mag, t)

    def mach_number(self, t):
        z = self._at(self.states[:, 2], t)
        speed = self._at(np.linalg.norm(self.states[:, 3:6], axis=1), t)
        sound = np.interp(z, self.model.z_grid_m, self.model.sound_speed_m_s)
        value = speed / np.maximum(sound, 1.0)
        return float(value) if np.isscalar(t) else value

    def dynamic_pressure(self, t):
        z = self._at(self.states[:, 2], t)
        speed = self._at(np.linalg.norm(self.states[:, 3:6], axis=1), t)
        rho = np.interp(z, self.model.z_grid_m, self.model.density_kg_m3)
        value = 0.5 * rho * speed * speed
        return float(value) if np.isscalar(t) else value

    def angle_of_attack(self, t):
        comps = [self._at(self.states[:, i], t) for i in range(13)]
        x, y, z, vx, vy, vz, q0, q1, q2, q3, wx, wy, wz = comps
        wind_x = np.interp(z, self.model.z_grid_m, self.model.wind_x_m_s)
        wind_y = np.interp(z, self.model.z_grid_m, self.model.wind_y_m_s)
        rvx, rvy, rvz = vx - wind_x, vy - wind_y, vz
        speed = np.sqrt(rvx * rvx + rvy * rvy + rvz * rvz)
        vb_z = _qrot_inv(q0, q1, q2, q3, rvx, rvy, rvz)[2]
        safe_speed = np.maximum(speed, 1e-9)
        value = np.degrees(np.arccos(np.clip(vb_z / safe_speed, -1.0, 1.0)))
        value = np.where(speed > 1e-9, value, 0.0)
        return float(value) if np.isscalar(t) else value

    def angle_of_sideslip(self, t):
        comps = [self._at(self.states[:, i], t) for i in range(13)]
        x, y, z, vx, vy, vz, q0, q1, q2, q3, wx, wy, wz = comps
        wind_x = np.interp(z, self.model.z_grid_m, self.model.wind_x_m_s)
        wind_y = np.interp(z, self.model.z_grid_m, self.model.wind_y_m_s)
        rvx, rvy, rvz = vx - wind_x, vy - wind_y, vz
        speed = np.sqrt(rvx * rvx + rvy * rvy + rvz * rvz)
        vb_y = _qrot_inv(q0, q1, q2, q3, rvx, rvy, rvz)[1]
        value = np.degrees(np.arcsin(np.clip(vb_y / np.maximum(speed, 1e-9), -1.0, 1.0)))
        value = np.where(speed > 1e-9, value, 0.0)
        return float(value) if np.isscalar(t) else value

    def attitude_vector_x(self, t):
        q = [self._at(self.states[:, i], t) for i in (6, 7, 8, 9)]
        return _qrot(*q, 1.0, 0.0, 0.0)[0]

    def attitude_vector_y(self, t):
        q = [self._at(self.states[:, i], t) for i in (6, 7, 8, 9)]
        return _qrot(*q, 0.0, 1.0, 0.0)[1]

    def attitude_vector_z(self, t):
        q = [self._at(self.states[:, i], t) for i in (6, 7, 8, 9)]
        return _qrot(*q, 0.0, 0.0, 1.0)[2]

    def stream_velocity_x(self, t):
        q = [self._at(self.states[:, i], t) for i in (6, 7, 8, 9)]
        z = self._at(self.states[:, 2], t)
        vx = self._at(self.states[:, 3], t)
        wind = np.interp(z, self.model.z_grid_m, self.model.wind_x_m_s)
        return wind - vx

    def stream_velocity_y(self, t):
        z = self._at(self.states[:, 2], t)
        vy = self._at(self.states[:, 4], t)
        wind = np.interp(z, self.model.z_grid_m, self.model.wind_y_m_s)
        return wind - vy

    def stream_velocity_z(self, t):
        return -self._at(self.states[:, 5], t)

    def static_margin(self, t):
        value = np.interp(t, self.model.time_s, self.model.static_margin_time)
        return float(value) if np.isscalar(t) else value
