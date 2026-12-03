"""Stable signatures for comparing compiled model and trajectory runs."""

from __future__ import annotations

import hashlib
import json

import numpy as np


def _hash_array(digest, value):
    array = np.ascontiguousarray(value)
    digest.update(str(array.shape).encode("ascii"))
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(array.tobytes())


def model_arrays(model):
    """Return the model as a flat dictionary of arrays for diagnostics."""
    arrays = {}
    for name in sorted(vars(model)):
        value = getattr(model, name)
        if isinstance(value, np.ndarray):
            arrays[name] = np.asarray(value)
        elif name == "fin_loads" and value is not None:
            for field in sorted(vars(value)):
                item = getattr(value, field)
                if isinstance(item, np.ndarray):
                    arrays[f"fin_{field}"] = np.asarray(item)
    return arrays


def dump_model(path, model):
    """Write all numerical model fields to a compressed NPZ file."""
    np.savez_compressed(path, **model_arrays(model))


def model_signature(model):
    """Hash the numerical content of an ``AscentModel`` and fin tables."""
    digest = hashlib.sha256()
    for name in sorted(vars(model)):
        value = getattr(model, name)
        if isinstance(value, np.ndarray):
            digest.update(name.encode("ascii"))
            _hash_array(digest, value)
        elif name == "fin_loads" and value is not None:
            digest.update(b"fin_loads")
            for field in sorted(vars(value)):
                item = getattr(value, field)
                if isinstance(item, np.ndarray):
                    digest.update(field.encode("ascii"))
                    _hash_array(digest, item)
                else:
                    digest.update(f"{field}={item}".encode("utf-8"))
        elif isinstance(value, (int, float, str, bool)) or value is None:
            digest.update(f"{name}={value}".encode("utf-8"))
    return digest.hexdigest()


def _none_to_nan(value):
    """Convert ``None`` placeholders (from nan/inf cleanup) back to NaN."""
    if value is None:
        return float("nan")
    if isinstance(value, list):
        return [_none_to_nan(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_none_to_nan(item) for item in value)
    return value


def _literal_with_nan(text):
    """Parse a Python-repr trace string that contains ``nan``/``inf``."""
    import ast
    import re

    cleaned = re.sub(
        r"(?<![\w.])[-+]?nan(?![\w])", "None", text, flags=re.IGNORECASE
    )
    cleaned = re.sub(
        r"(?<![\w.])[-+]?inf(?:inity)?(?![\w])", "None", cleaned,
        flags=re.IGNORECASE,
    )
    return _none_to_nan(ast.literal_eval(cleaned))


def parse_trace(raw):
    """Parse a Monte Carlo trace value (in-memory list or CSV cell).

    Accepts Python-repr text, JSON, and lists already decoded by the worker.
    ``nan`` and ``inf`` tokens are allowed; ``str(list)`` renders them as bare
    names that :func:`ast.literal_eval` rejects.
    """
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return list(raw)
    text = str(raw).strip()
    if not text:
        return []
    value = None
    try:
        import ast
        value = ast.literal_eval(text)
    except Exception:
        try:
            value = json.loads(text)
        except Exception:
            try:
                value = _literal_with_nan(text)
            except Exception:
                return []
    if not isinstance(value, (list, tuple)):
        return []
    return list(value)


def trajectory_trace(result, every=50, include_state=False):
    """Return a compact time/state checksum trace for first-divergence work."""
    if not hasattr(result, "times") and hasattr(result, "result"):
        result = result.result
    times = np.asarray(result.times, dtype=float)
    states = np.asarray(result.states, dtype=float)
    every = max(int(every), 1)
    rows = []
    indices = list(range(0, len(times), every))
    if len(times) and (not indices or indices[-1] != len(times) - 1):
        indices.append(len(times) - 1)
    for index in indices:
        digest = hashlib.sha256()
        _hash_array(digest, states[index])
        row = [float(times[index]), digest.hexdigest()[:24]]
        if include_state:
            row.append(states[index].tolist())
        rows.append(row)
    return rows


def _empty_landing():
    nan = float("nan")
    return {
        "landing_x_m": nan,
        "landing_y_m": nan,
        "landing_z_m": nan,
        "landing_agl_m": nan,
        "landing_time_s": nan,
        "landing_downrange_m": nan,
        "landing_bearing_deg": nan,
        "landing_speed_m_s": nan,
        "landed": False,
    }


def landing_fields(result, elevation_m=0.0):
    """Return landing position/time/speed fields for one trajectory.

    ``result`` may be an :class:`AscentResult` or a ``StagedFlightResult``.
    ``landed`` is true when the final altitude is within 1 m of the launch
    ground level.
    """
    if result is None:
        return _empty_landing()
    if not hasattr(result, "states") and hasattr(result, "result"):
        result = result.result
    times = np.asarray(result.times, dtype=float)
    states = np.asarray(result.states, dtype=float)
    if times.size == 0 or states.ndim != 2 or states.shape[0] == 0:
        return _empty_landing()
    last = states[-1]
    x = float(last[0])
    y = float(last[1])
    z = float(last[2])
    agl = z - float(elevation_m)
    landing_time = float(times[-1])
    for event in getattr(result, "events", ()):
        if isinstance(event, dict) and event.get("name") == "ground":
            landing_time = float(event.get("time", landing_time))
            break
    return {
        "landing_x_m": x,
        "landing_y_m": y,
        "landing_z_m": z,
        "landing_agl_m": agl,
        "landing_time_s": landing_time,
        "landing_downrange_m": float(np.hypot(x, y)),
        "landing_bearing_deg": float(np.degrees(np.arctan2(x, y)) % 360.0),
        "landing_speed_m_s": float(np.linalg.norm(last[3:6])),
        "landed": bool(-1.0 <= agl <= 1.0),
    }


def trajectory_signature(result):
    """Hash the state/event content used for trajectory comparison."""
    separation = getattr(result, "separation_state", None)
    if not hasattr(result, "times") and hasattr(result, "result"):
        result = result.result
    digest = hashlib.sha256()
    _hash_array(digest, result.times)
    _hash_array(digest, result.states)
    if separation is not None:
        _hash_array(digest, separation)
    for event in getattr(result, "events", ()):
        digest.update(str(event.get("name")).encode("utf-8"))
        digest.update(str(event.get("phase")).encode("utf-8"))
        digest.update(f"{float(event.get('time', 0.0)):.12g}".encode("ascii"))
        _hash_array(digest, np.asarray(event.get("state", []), dtype=float))
    return digest.hexdigest()
