"""Stable signatures for comparing compiled model and trajectory runs."""

from __future__ import annotations

import hashlib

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
