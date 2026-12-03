"""In-process and on-disk cache for compiled ascent stage models.

RocketPy ``Rocket``/``Environment`` objects are not reliably picklable because
they contain local closures.  The compiled ``AscentModel`` is pure arrays plus
a small fin-load table, so it is safe to cache independently.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile

CACHE_VERSION = "ramstars-6dof-model-v14"


def _normalize_config(value):
    """Replace volatile temporary paths with stable content digests.

    ``load_openrocket_config`` extracts embedded motors into a PID-specific
    temp directory, so the raw config contains paths like
    ``/tmp/ork_extracted_motors/pid-1234/...``.  Those change every run and
    would make the cache key never match.  Replace each temp path with the
    SHA-256 digest of the file it points to (the file contents are stable
    across runs), so the key is deterministic.
    """
    if isinstance(value, dict):
        return {k: _normalize_config(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_config(v) for v in value]
    if isinstance(value, str) and "/tmp/" in value:
        return "motor:" + _file_digest(value)
    return value


def _file_digest(path):
    if not path:
        return ""
    try:
        handle = Path(path).expanduser().open("rb")
    except Exception:
        return str(path)
    digest = hashlib.sha256()
    with handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_key(config, *, elevation_m, method, time_end_s, include_motor,
              local_skin_friction, drag_scale, drag_alpha_deg, k_roughness,
              roll_model=None, roll_3d_factor=None,
              nozzle_exit_diameter_m=None):
    """Build a deterministic key for one stage model."""
    config = _normalize_config(config)
    payload = {
        "version": CACHE_VERSION,
        "config": config,
        "elevation_m": float(elevation_m),
        "method": str(method),
        "time_end_s": float(time_end_s),
        "include_motor": bool(include_motor),
        "local_skin_friction": local_skin_friction,
        "drag_scale": float(drag_scale),
        "drag_alpha_deg": float(drag_alpha_deg),
        "k_roughness": (
            None if k_roughness is None else float(k_roughness)
        ),
        "roll_model": (
            None if roll_model is None else str(roll_model)
        ),
        "roll_3d_factor": (
            None if roll_3d_factor is None else float(roll_3d_factor)
        ),
        "nozzle_exit_diameter_m": (
            None if nozzle_exit_diameter_m is None
            else float(nozzle_exit_diameter_m)
        ),
    }
    encoded = json.dumps(
        payload, sort_keys=True, default=str, separators=(",", ":")
    ).encode("utf-8")
    digest = hashlib.sha256(encoded)
    motor_path = config.get("embedded_motor_path")
    if motor_path:
        digest.update(_file_digest(motor_path).encode("ascii"))
    return digest.hexdigest()


@dataclass
class ModelCacheStats:
    hits: int = 0
    misses: int = 0
    disk_hits: int = 0
    writes: int = 0


class AscentModelCache:
    """Small LRU plus optional persistent cache for ``AscentModel``."""

    def __init__(self, max_entries=24, disk=True, directory=None):
        self.max_entries = max(int(max_entries), 1)
        self.memory = OrderedDict()
        self.stats = ModelCacheStats()
        self.disk = bool(disk) and os.environ.get(
            "RAMSTARS_DISABLE_MODEL_CACHE", ""
        ).lower() not in ("1", "true", "yes")
        if directory is None:
            directory = Path(
                os.environ.get(
                    "RAMSTARS_MODEL_CACHE_DIR",
                    Path.home() / ".cache" / "RamSTARS" / "6dof_models",
                )
            )
        self.directory = Path(directory).expanduser()

    def _disk_path(self, key):
        return self.directory / f"{key}.pkl"

    def get(self, key):
        if key in self.memory:
            self.memory.move_to_end(key)
            self.stats.hits += 1
            return self.memory[key]
        if self.disk:
            path = self._disk_path(key)
            try:
                with path.open("rb") as handle:
                    model = pickle.load(handle)
                self._remember(key, model)
                self.stats.disk_hits += 1
                return model
            except Exception:
                pass
        self.stats.misses += 1
        return None

    def put(self, key, model):
        self._remember(key, model)
        if not self.disk:
            return
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self._disk_path(key)
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{key}.", suffix=".tmp", dir=self.directory
            )
            try:
                with os.fdopen(fd, "wb") as handle:
                    pickle.dump(model, handle, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(tmp_name, path)
            finally:
                try:
                    os.unlink(tmp_name)
                except FileNotFoundError:
                    pass
            self.stats.writes += 1
        except Exception:
            # A read-only or full cache directory must not break a flight.
            pass

    def _remember(self, key, model):
        self.memory[key] = model
        self.memory.move_to_end(key)
        while len(self.memory) > self.max_entries:
            self.memory.popitem(last=False)

    def clear(self):
        self.memory.clear()
        if self.directory.exists():
            for path in self.directory.glob("*.pkl"):
                try:
                    path.unlink()
                except OSError:
                    pass
        self.stats = ModelCacheStats()


_DEFAULT_CACHE = AscentModelCache()


def default_cache():
    return _DEFAULT_CACHE
