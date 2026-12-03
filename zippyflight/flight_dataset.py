"""Compressed flight-trajectory dataset (zfp or piecewise Chebyshev).

The Monte Carlo summary CSV keeps only scalar metrics.  For full trajectories
we store a dense ``(n_runs, n_times, n_channels)`` float32 block in a single
``.npz`` file, compressed either with

* **zfp** (error-bounded floating-point compression), or
* **piecewise Chebyshev** fits (coefficient storage for smooth channels).

Both formats are read back into the same dense block, so callers do not need
to know which was used.

Example::

    from ramstars_6dof.flight_dataset import read_dataset
    block, times, channels = read_dataset("flights.npz")
    altitude = block[:, :, channels.index("altitude_agl_m")]
"""

from __future__ import annotations

import numpy as np

try:  # optional dependency
    import zfpy
except Exception:  # pragma: no cover
    zfpy = None


def write_zfp(path, block, times, channels, tolerance=1e-3,
              end_times=None):
    """Write ``block`` compressed with zfp (falls back to raw float32)."""
    block = np.ascontiguousarray(block, dtype=np.float32)
    times = np.asarray(times, dtype=np.float64)
    channels = np.asarray(list(channels))
    payload = {
        "format": np.array("zfp"),
        "shape": np.array(block.shape, dtype=np.int64),
        "channels": channels,
        "times": times,
        "tolerance": np.array(float(tolerance)),
    }
    if end_times is not None:
        payload["end_times"] = np.asarray(end_times, dtype=np.float64)
    if zfpy is not None:
        compressed = zfpy.compress_numpy(block, tolerance=float(tolerance))
        payload["data"] = np.frombuffer(compressed, dtype=np.uint8).copy()
        payload["compressed"] = np.array(True)
    else:
        payload["data"] = block.reshape(-1)
        payload["compressed"] = np.array(False)
    np.savez_compressed(path, **payload)


def _segment_indices(times, breaks):
    """Assign each time to exactly one half-open Chebyshev segment."""
    index = np.searchsorted(breaks, times, side="right") - 1
    return np.clip(index, 0, len(breaks) - 2)


def _chebyshev_fit_block(block, times, degree, segments):
    from numpy.polynomial import Chebyshev

    n_runs, _n_times, n_ch = block.shape
    times = np.asarray(times, dtype=np.float64)
    breaks = np.linspace(float(times[0]), float(times[-1]), int(segments) + 1)
    n_seg = len(breaks) - 1
    coeffs = np.zeros(
        (n_runs, n_ch, n_seg, int(degree) + 1), dtype=np.float32
    )
    seg_index = _segment_indices(times, breaks)
    for r in range(n_runs):
        for c in range(n_ch):
            y = block[r, :, c].astype(np.float64)
            for s in range(n_seg):
                mask = seg_index == s
                count = int(np.count_nonzero(mask))
                if count < 2:
                    # Borrow neighbouring samples so the segment still has
                    # a defined polynomial.
                    lo = max(s - 1, 0)
                    hi = min(s + 1, n_seg - 1)
                    mask = (seg_index >= lo) & (seg_index <= hi)
                    count = int(np.count_nonzero(mask))
                    if count < 2:
                        continue
                deg = min(int(degree), count - 1)
                fit = Chebyshev.fit(
                    times[mask], y[mask], deg,
                    domain=[breaks[s], breaks[s + 1]],
                )
                coeffs[r, c, s, : fit.coef.size] = fit.coef
    return coeffs, breaks


def _chebyshev_eval_block(coeffs, breaks, times):
    from numpy.polynomial import Chebyshev

    times = np.asarray(times, dtype=np.float64)
    n_runs, n_ch, n_seg, _n_coef = coeffs.shape
    block = np.zeros((n_runs, times.size, n_ch), dtype=np.float32)
    seg_index = _segment_indices(times, breaks)
    for s in range(n_seg):
        mask = seg_index == s
        if not np.any(mask):
            continue
        for r in range(n_runs):
            for c in range(n_ch):
                fit = Chebyshev(
                    coeffs[r, c, s], domain=[breaks[s], breaks[s + 1]]
                )
                block[r, mask, c] = fit(times[mask])
    return block


def write_chebyshev(path, block, times, channels, degree=12, segments=12,
                    end_times=None):
    """Write ``block`` as piecewise-Chebyshev coefficients."""
    block = np.ascontiguousarray(block, dtype=np.float32)
    times = np.asarray(times, dtype=np.float64)
    channels = np.asarray(list(channels))
    coeffs, breaks = _chebyshev_fit_block(
        block, times, int(degree), int(segments)
    )
    payload = {
        "format": np.array("chebyshev"),
        "shape": np.array(block.shape, dtype=np.int64),
        "channels": channels,
        "times": times,
        "degree": np.array(int(degree)),
        "segments": np.array(int(segments)),
        "breaks": breaks,
        "coeffs": coeffs,
    }
    if end_times is not None:
        payload["end_times"] = np.asarray(end_times, dtype=np.float64)
    np.savez_compressed(path, **payload)


def write_dataset(path, block, times, channels, method="zfp", **kwargs):
    """Write a dataset using ``method`` ("zfp" or "chebyshev")."""
    method = str(method).lower()
    end_times = kwargs.get("end_times")
    if method in ("zfp", "lossy"):
        write_zfp(
            path, block, times, channels,
            tolerance=float(kwargs.get("tolerance", 1e-3)),
            end_times=end_times,
        )
    elif method in ("chebyshev", "cheb", "poly"):
        write_chebyshev(
            path, block, times, channels,
            degree=int(kwargs.get("degree", 12)),
            segments=int(kwargs.get("segments", 12)),
            end_times=end_times,
        )
    else:
        raise ValueError(f"Unknown dataset method: {method}")


def read_end_times(path):
    """Return per-run end times stored in a dataset, or ``None``."""
    with np.load(path, allow_pickle=False) as data:
        if "end_times" not in data:
            return None
        return np.asarray(data["end_times"], dtype=np.float64)


def read_dataset(path):
    """Read a dataset written by :func:`write_dataset`.

    Returns ``(block, times, channels)`` where ``block`` is a float32
    ``(n_runs, n_times, n_channels)`` array.
    """
    with np.load(path, allow_pickle=False) as data:
        fmt = str(data["format"])
        channels = [str(c) for c in data["channels"]]
        times = np.asarray(data["times"], dtype=np.float64)
        shape = tuple(int(v) for v in data["shape"])
        if fmt == "zfp":
            raw = data["data"].tobytes()
            if bool(data["compressed"]):
                if zfpy is None:
                    raise RuntimeError(
                        "Dataset is zfp-compressed but zfpy is not "
                        "installed; install zfpy or rebuild with "
                        "--format chebyshev."
                    )
                block = np.asarray(zfpy.decompress_numpy(raw))
            else:
                block = np.asarray(data["data"]).reshape(shape)
            block = block.astype(np.float32, copy=False)
        elif fmt == "chebyshev":
            block = _chebyshev_eval_block(
                np.asarray(data["coeffs"]),
                np.asarray(data["breaks"], dtype=np.float64),
                times,
            )
        else:
            raise ValueError(f"Unknown dataset format: {fmt}")
    return block, times, channels


CHANNEL_NAMES = (
    "altitude_agl_m",
    "speed_m_s",
    "vertical_speed_m_s",
    "downrange_m",
    "roll_deg",
)

RAW_CHANNEL_NAMES = (
    "x_m",
    "y_m",
    "z_m",
    "vx_m_s",
    "vy_m_s",
    "vz_m_s",
    "q0",
    "q1",
    "q2",
    "q3",
    "wx_rad_s",
    "wy_rad_s",
    "wz_rad_s",
)

ALL_CHANNEL_NAMES = CHANNEL_NAMES + RAW_CHANNEL_NAMES


def _dedupe(times, states):
    """Drop repeated timestamps so ``numpy.interp`` sees a rising axis."""
    times = np.asarray(times, dtype=np.float64)
    states = np.asarray(states, dtype=np.float64)
    if times.size <= 1:
        return times, states
    keep = np.concatenate(([True], np.diff(times) > 0.0))
    return times[keep], states[keep]


def _interp_states(src_times, src_states, times):
    out = np.empty((times.size, src_states.shape[1]), dtype=np.float64)
    for column in range(src_states.shape[1]):
        out[:, column] = np.interp(
            times, src_times, src_states[:, column]
        )
    return out


def _channels_from_states(states, elevation_m=0.0, names=CHANNEL_NAMES):
    x = states[:, 0]
    y = states[:, 1]
    z = states[:, 2]
    vx = states[:, 3]
    vy = states[:, 4]
    vz = states[:, 5]
    q0 = states[:, 6]
    q1 = states[:, 7]
    q2 = states[:, 8]
    q3 = states[:, 9]
    speed = np.sqrt(vx * vx + vy * vy + vz * vz)
    downrange = np.hypot(x, y)
    roll = np.degrees(
        np.arctan2(
            2.0 * (q0 * q1 + q2 * q3),
            1.0 - 2.0 * (q1 * q1 + q2 * q2),
        )
    )
    table = {
        "altitude_agl_m": z - float(elevation_m),
        "speed_m_s": speed,
        "vertical_speed_m_s": vz,
        "downrange_m": downrange,
        "roll_deg": roll,
        "x_m": x,
        "y_m": y,
        "z_m": z,
        "vx_m_s": vx,
        "vy_m_s": vy,
        "vz_m_s": vz,
        "q0": q0,
        "q1": q1,
        "q2": q2,
        "q3": q3,
        "wx_rad_s": states[:, 10],
        "wy_rad_s": states[:, 11],
        "wz_rad_s": states[:, 12],
    }
    return np.stack([table[name] for name in names], axis=1)


def build_block(trajectories, times, elevation_m=0.0, channels=CHANNEL_NAMES):
    """Interpolate ``(time, state)`` pairs onto a shared time grid.

    ``elevation_m`` may be a scalar (applied to every run) or one launch
    elevation per trajectory.  The returned block is float32 with shape
    ``(n_runs, n_times, n_channels)``.
    """
    times = np.asarray(times, dtype=np.float64)
    channels = tuple(channels)
    count = len(trajectories)
    if np.isscalar(elevation_m):
        elevations = [float(elevation_m)] * count
    else:
        elevations = [float(value) for value in elevation_m]
    rows = []
    for (src_times, src_states), elevation in zip(trajectories, elevations):
        source_t, source_s = _dedupe(src_times, src_states)
        if source_t.size < 2:
            rows.append(
                np.zeros((times.size, len(channels)), dtype=np.float64)
            )
            continue
        states = _interp_states(source_t, source_s, times)
        rows.append(_channels_from_states(states, elevation, channels))
    if not rows:
        return np.zeros((0, times.size, len(channels)), dtype=np.float32)
    return np.stack(rows, axis=0).astype(np.float32)


def default_times(trajectories, dt=0.1, max_time=None):
    """Return a uniform time grid spanning the trajectories."""
    ends = [
        float(np.max(np.asarray(t, dtype=np.float64)))
        for t, _ in trajectories
        if len(t)
    ]
    if not ends:
        return np.zeros(1)
    end = float(max(ends))
    if max_time is not None:
        end = min(end, float(max_time))
    dt = max(float(dt), 1e-6)
    samples = max(int(round(end / dt)) + 1, 2)
    return np.linspace(0.0, end, samples)
