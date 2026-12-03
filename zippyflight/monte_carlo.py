"""Parallel Monte Carlo runner for the compiled staged 6DOF path.

Each worker has its own Numba kernel and in-process model cache.  The on-disk
model cache is shared, so the first worker builds the four stage models and
the remaining workers reuse them.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import atexit
import csv
import json
import math
import multiprocessing
import os
import subprocess
import sys
import threading

import numpy as np

from .cache import AscentModelCache
from .diagnostics import (
    landing_fields, model_signature, trajectory_signature, trajectory_trace,
)


@dataclass
class MonteCarloRun:
    run_id: int
    ork_path: str
    elevation_m: float
    method: str
    dt_s: float
    max_time_s: float
    ignition_delay_s: float
    rail_length_m: float
    inclination_deg: float
    heading_deg: float
    recovery_dt_s: float = 0.2
    recovery_cd_scale: float = 1.0
    recovery_lag_offset_s: float = 0.0
    recovery_inflation_scale: float = 1.0
    recovery_altitude_offset_m: float = 0.0
    mass_scale: float = 1.0
    thrust_scale: float = 1.0
    cd_scale: float = 1.0
    cg_offset_m: float = 0.0
    fin_cant_deg: float | None = None
    local_skin_friction: bool | None = None
    skin_friction_model: str | None = None
    k_roughness_m: float | None = None
    drag_scale: float = 1.0
    drag_alpha_deg: float = 0.0
    roll_model: str | None = None
    roll_3d_factor: float | None = None
    nozzle_exit_diameter_m: float | None = None
    wind_u_offset_m_s: float = 0.0
    wind_v_offset_m_s: float = 0.0
    wind_profile: list | None = None
    wind_profile_altitude_ref: str = "agl"
    wind_profile_mode: str = "offset"
    cache_dir: str | None = None
    use_cache: bool = True
    numba_cache: bool = False
    trace: bool = False
    trace_every: int = 50
    trace_states: bool = False


def _simulate(run: MonteCarloRun):
    """Run one sampled case and return the full ``StagedFlightResult``.

    The kernel is imported only after the worker-specific Numba cache
    directory is selected, so isolated workers and the dataset builder
    share the same setup.
    """
    if run.numba_cache:
        root = os.environ.get("RAMSTARS_NUMBA_CACHE_ROOT")
        if not root:
            root = os.environ.get(
                "NUMBA_CACHE_DIR",
                os.path.expanduser("~/.cache/RamSTARS/numba_workers"),
            )
            os.environ["RAMSTARS_NUMBA_CACHE_ROOT"] = root
        identity = getattr(
            multiprocessing.current_process(), "_identity", ()
        )
        slot = identity[0] if identity else "parent"
        worker_dir = os.path.join(root, f"worker-{slot}")
        os.makedirs(worker_dir, exist_ok=True)
        os.environ["NUMBA_CACHE_DIR"] = worker_dir
        os.environ["RAMSTARS_NUMBA_CACHE"] = "1"
    else:
        os.environ["RAMSTARS_NUMBA_CACHE"] = "0"
    from .stages import simulate_staged_branches
    cache = (
        AscentModelCache(directory=run.cache_dir)
        if run.use_cache else False
    )
    return simulate_staged_branches(
        run.ork_path,
        elevation_m=run.elevation_m,
        method=run.method,
        separation="burnout",
        sustainer_ignition_delay_s=run.ignition_delay_s,
        max_time_s=run.max_time_s,
        dt_s=run.dt_s,
        recovery_dt_s=run.recovery_dt_s,
        recovery_cd_scale=run.recovery_cd_scale,
        recovery_lag_offset_s=run.recovery_lag_offset_s,
        recovery_inflation_scale=run.recovery_inflation_scale,
        recovery_altitude_offset_m=run.recovery_altitude_offset_m,
        rail_inclination_deg=run.inclination_deg,
        rail_heading_deg=run.heading_deg,
        rail_length_m=run.rail_length_m,
        mass_scale=run.mass_scale,
        thrust_scale=run.thrust_scale,
        cd_scale=run.cd_scale,
        cg_offset_m=run.cg_offset_m,
        fin_cant_deg=run.fin_cant_deg,
        local_skin_friction=run.local_skin_friction,
        skin_friction_model=run.skin_friction_model,
        k_roughness_m=run.k_roughness_m,
        drag_scale=run.drag_scale,
        drag_alpha_deg=run.drag_alpha_deg,
        roll_model=run.roll_model,
        roll_3d_factor=run.roll_3d_factor,
        nozzle_exit_diameter_m=run.nozzle_exit_diameter_m,
        wind_u_offset_m_s=run.wind_u_offset_m_s,
        wind_v_offset_m_s=run.wind_v_offset_m_s,
        wind_profile=run.wind_profile,
        wind_profile_altitude_ref=run.wind_profile_altitude_ref,
        wind_profile_mode=run.wind_profile_mode,
        cache=cache,
    )


def _one_run(run: MonteCarloRun):
    try:
        result = _simulate(run)
        separation_state = result.separation_state
        single_stage = bool(getattr(result, "single_stage", False))
        separation_agl = (
            float("nan") if single_stage
            else float(separation_state[2] - run.elevation_m)
        )
        booster_apogee = (
            float("nan") if single_stage
            else float(result.booster_result.apogee)
        )
        landing = landing_fields(result, run.elevation_m)
        return {
            "run_id": run.run_id,
            "apogee_agl_m": float(result.result.apogee),
            "apogee_time_s": float(result.result.apogee_time),
            "max_speed_m_s": float(result.result.max_speed),
            "max_mach": float(result.result.max_mach_number),
            "separation_time_s": float(result.separation_time_s),
            "separation_agl_m": separation_agl,
            "booster_apogee_agl_m": booster_apogee,
            "recovery_cd_scale": float(run.recovery_cd_scale),
            "recovery_lag_offset_s": float(run.recovery_lag_offset_s),
            "recovery_inflation_scale": float(
                run.recovery_inflation_scale
            ),
            "recovery_altitude_offset_m": float(
                run.recovery_altitude_offset_m
            ),
            **landing,
            "single_stage": bool(single_stage),
            "model_signature": model_signature(result.sustainer_model),
            "stack_signature": model_signature(result.stack_model),
            "trajectory_signature": trajectory_signature(result),
            "trace": (
                trajectory_trace(
                    result, every=run.trace_every,
                    include_state=run.trace_states,
                )
                if run.trace else None
            ),
            "mass_scale": run.mass_scale,
            "thrust_scale": run.thrust_scale,
            "cd_scale": run.cd_scale,
            "wind_u_offset_m_s": run.wind_u_offset_m_s,
            "wind_v_offset_m_s": run.wind_v_offset_m_s,
            "inclination_deg": run.inclination_deg,
            "heading_deg": run.heading_deg,
            "rail_length_m": run.rail_length_m,
            "ok": True,
            "error": "",
        }
    except Exception as exc:
        return {
            "run_id": run.run_id,
            "apogee_agl_m": float("nan"),
            "apogee_time_s": float("nan"),
            "max_speed_m_s": float("nan"),
            "max_mach": float("nan"),
            "separation_time_s": float("nan"),
            "separation_agl_m": float("nan"),
            "booster_apogee_agl_m": float("nan"),
            "recovery_cd_scale": float(run.recovery_cd_scale),
            "recovery_lag_offset_s": float(run.recovery_lag_offset_s),
            "recovery_inflation_scale": float(
                run.recovery_inflation_scale
            ),
            "recovery_altitude_offset_m": float(
                run.recovery_altitude_offset_m
            ),
            **landing_fields(None, run.elevation_m),
            "single_stage": False,
            "mass_scale": run.mass_scale,
            "thrust_scale": run.thrust_scale,
            "cd_scale": run.cd_scale,
            "wind_u_offset_m_s": run.wind_u_offset_m_s,
            "wind_v_offset_m_s": run.wind_v_offset_m_s,
            "inclination_deg": run.inclination_deg,
            "heading_deg": run.heading_deg,
            "rail_length_m": run.rail_length_m,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def sample_runs(
    *,
    ork_path,
    runs,
    seed=12345,
    elevation_m=0.0,
    method="rasaero",
    dt_s=0.01,
    max_time_s=200.0,
    recovery_dt_s=0.2,
    ignition_delay_s=15.0,
    inclination_deg=85.0,
    inclination_sigma_deg=0.0,
    heading_deg=0.0,
    heading_sigma_deg=0.0,
    rail_length_m=5.0,
    rail_sigma_m=0.0,
    mass_sigma=0.0,
    thrust_sigma=0.0,
    cd_sigma=0.0,
    recovery_cd_sigma=0.0,
    recovery_lag_sigma_s=0.0,
    recovery_inflation_sigma=0.0,
    recovery_altitude_sigma_m=0.0,
    cg_offset_m=0.0,
    fin_cant_deg=None,
    local_skin_friction=None,
    skin_friction_model=None,
    k_roughness_m=None,
    drag_scale=1.0,
    drag_alpha_deg=0.0,
    roll_model=None,
    roll_3d_factor=None,
    nozzle_exit_diameter_m=None,
    wind_u_mean=0.0,
    wind_u_sigma=0.0,
    wind_v_mean=0.0,
    wind_v_sigma=0.0,
    wind_speed_mean=0.0,
    wind_speed_sigma=0.0,
    wind_direction_mean_deg=0.0,
    wind_direction_sigma_deg=0.0,
    wind_profile=None,
    wind_profile_altitude_ref="agl",
    wind_profile_mode="offset",
    wind_profile_u_sigma=0.0,
    wind_profile_v_sigma=0.0,
    wind_profile_speed_sigma=0.0,
    wind_profile_direction_sigma_deg=0.0,
    cache_dir=None,
    use_cache=True,
    numba_cache=False,
    trace=False,
    trace_every=50,
    trace_states=False,
):
    rng = np.random.default_rng(int(seed))
    runs = max(int(runs), 1)
    mass = np.clip(
        rng.normal(1.0, float(mass_sigma), runs) if mass_sigma > 0
        else np.ones(runs),
        0.5, 1.5,
    )
    thrust = np.clip(
        rng.normal(1.0, float(thrust_sigma), runs) if thrust_sigma > 0
        else np.ones(runs),
        0.5, 1.5,
    )
    cd = np.clip(
        rng.normal(1.0, float(cd_sigma), runs) if cd_sigma > 0
        else np.ones(runs),
        0.5, 1.5,
    )
    incl = (
        rng.normal(float(inclination_deg), float(inclination_sigma_deg), runs)
        if inclination_sigma_deg > 0
        else np.full(runs, float(inclination_deg))
    )
    heading = (
        rng.normal(float(heading_deg), float(heading_sigma_deg), runs)
        if heading_sigma_deg > 0
        else np.full(runs, float(heading_deg))
    )
    rail = np.clip(
        rng.normal(float(rail_length_m), float(rail_sigma_m), runs)
        if rail_sigma_m > 0 else np.full(runs, float(rail_length_m)),
        0.5, 50.0,
    )
    recovery_cd = (
        np.clip(
            rng.normal(1.0, float(recovery_cd_sigma), runs), 0.2, 3.0
        )
        if recovery_cd_sigma > 0 else np.ones(runs)
    )
    recovery_lag = (
        rng.normal(0.0, float(recovery_lag_sigma_s), runs)
        if recovery_lag_sigma_s > 0 else np.zeros(runs)
    )
    recovery_inflation = (
        np.clip(
            rng.normal(1.0, float(recovery_inflation_sigma), runs),
            0.1, 3.0,
        )
        if recovery_inflation_sigma > 0 else np.ones(runs)
    )
    recovery_altitude = (
        rng.normal(0.0, float(recovery_altitude_sigma_m), runs)
        if recovery_altitude_sigma_m > 0 else np.zeros(runs)
    )
    wind_u = (
        rng.normal(float(wind_u_mean), float(wind_u_sigma), runs)
        if wind_u_sigma > 0 else np.full(runs, float(wind_u_mean))
    )
    wind_v = (
        rng.normal(float(wind_v_mean), float(wind_v_sigma), runs)
        if wind_v_sigma > 0 else np.full(runs, float(wind_v_mean))
    )
    if wind_speed_sigma > 0 or abs(wind_speed_mean) > 0:
        speed = np.abs(
            rng.normal(float(wind_speed_mean), float(wind_speed_sigma), runs)
            if wind_speed_sigma > 0 else np.full(runs, float(wind_speed_mean))
        )
        direction = np.radians(
            rng.normal(
                float(wind_direction_mean_deg),
                float(wind_direction_sigma_deg),
                runs,
            )
            if wind_direction_sigma_deg > 0
            else np.full(runs, float(wind_direction_mean_deg))
        )
        # Meteorological direction is the direction the wind comes FROM.
        wind_u = wind_u - speed * np.sin(direction)
        wind_v = wind_v - speed * np.cos(direction)
    sampled_profiles = []
    if wind_profile:
        for _ in range(runs):
            levels = []
            for level in wind_profile:
                alt = float(level.get("altitude_m", 0.0))
                if "u_mps" in level or "v_mps" in level:
                    u = float(level.get("u_mps", 0.0))
                    v = float(level.get("v_mps", 0.0))
                else:
                    spd = float(level.get("speed_mps", 0.0))
                    direct = math.radians(
                        float(level.get("direction_deg", 0.0))
                    )
                    u = -spd * math.sin(direct)
                    v = -spd * math.cos(direct)
                u_sig = float(level.get("u_sigma", wind_profile_u_sigma))
                v_sig = float(level.get("v_sigma", wind_profile_v_sigma))
                spd_sig = float(
                    level.get("speed_sigma", wind_profile_speed_sigma)
                )
                dir_sig = float(
                    level.get("direction_sigma_deg",
                              wind_profile_direction_sigma_deg)
                )
                if u_sig > 0:
                    u += float(rng.normal(0.0, u_sig))
                if v_sig > 0:
                    v += float(rng.normal(0.0, v_sig))
                if spd_sig > 0:
                    extra = abs(float(rng.normal(0.0, spd_sig)))
                    direct = math.radians(
                        float(rng.normal(
                            float(level.get("direction_deg", 0.0)),
                            dir_sig,
                        ))
                    ) if dir_sig > 0 else math.radians(
                        float(level.get("direction_deg", 0.0))
                    )
                    u -= extra * math.sin(direct)
                    v -= extra * math.cos(direct)
                levels.append({
                    "altitude_m": alt,
                    "u_mps": u,
                    "v_mps": v,
                })
            sampled_profiles.append(levels)
    return [
        MonteCarloRun(
            run_id=i,
            ork_path=str(ork_path),
            elevation_m=float(elevation_m),
            method=str(method),
            dt_s=float(dt_s),
            max_time_s=float(max_time_s),
            recovery_dt_s=float(recovery_dt_s),
            recovery_cd_scale=float(recovery_cd[i]),
            recovery_lag_offset_s=float(recovery_lag[i]),
            recovery_inflation_scale=float(recovery_inflation[i]),
            recovery_altitude_offset_m=float(recovery_altitude[i]),
            ignition_delay_s=float(ignition_delay_s),
            rail_length_m=float(rail[i]),
            inclination_deg=float(incl[i]),
            heading_deg=float(heading[i]),
            mass_scale=float(mass[i]),
            thrust_scale=float(thrust[i]),
            cd_scale=float(cd[i]),
            cg_offset_m=float(cg_offset_m),
            fin_cant_deg=(
                None if fin_cant_deg is None else float(fin_cant_deg)
            ),
            local_skin_friction=(
                None if local_skin_friction is None
                else bool(local_skin_friction)
            ),
            skin_friction_model=(
                None if skin_friction_model is None
                else str(skin_friction_model)
            ),
            k_roughness_m=(
                None if k_roughness_m is None else float(k_roughness_m)
            ),
            drag_scale=float(drag_scale),
            drag_alpha_deg=float(drag_alpha_deg),
            roll_model=(
                None if roll_model is None else str(roll_model)
            ),
            roll_3d_factor=(
                None if roll_3d_factor is None else float(roll_3d_factor)
            ),
            nozzle_exit_diameter_m=(
                None if nozzle_exit_diameter_m is None
                else float(nozzle_exit_diameter_m)
            ),
            wind_u_offset_m_s=float(wind_u[i]),
            wind_v_offset_m_s=float(wind_v[i]),
            wind_profile=(
                sampled_profiles[i] if sampled_profiles else None
            ),
            wind_profile_altitude_ref=str(wind_profile_altitude_ref),
            wind_profile_mode=str(wind_profile_mode),
            cache_dir=cache_dir,
            use_cache=bool(use_cache),
            numba_cache=bool(numba_cache),
            trace=bool(trace),
            trace_every=int(trace_every),
            trace_states=bool(trace_states),
        )
        for i in range(runs)
    ]


def _worker_command():
    """Return the command that starts an isolated MC worker process.

    In a frozen application ``python -m`` cannot import the bundled package,
    so the main executable exposes a dedicated worker entry point instead.
    """
    if getattr(sys, "frozen", False):
        return [sys.executable, "--ramstars-mc-worker"]
    return [sys.executable, "-m", "ramstars_6dof.mc_worker"]


def _worker_subprocess(slot, tasks, cache_root, numba_root, results):
    env = dict(os.environ)
    core_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = (
        core_dir + os.pathsep + env.get("PYTHONPATH", "")
    ).rstrip(os.pathsep)
    env["RAMSTARS_NUMBA_CACHE"] = "1"
    env["NUMBA_CACHE_DIR"] = os.path.join(numba_root, f"worker-{slot}")
    # Avoid native runtime thread pools inside short-lived workers.
    for key in (
        "NUMBA_NUM_THREADS", "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    ):
        env[key] = "1"
    os.makedirs(env["NUMBA_CACHE_DIR"], exist_ok=True)
    model_cache_dir = os.path.join(cache_root, f"worker-{slot}")
    os.makedirs(model_cache_dir, exist_ok=True)
    process = subprocess.Popen(
        _worker_command(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
        env=env,
    )
    try:
        for run in tasks:
            payload = asdict(run)
            payload["cache_dir"] = model_cache_dir if run.use_cache else None
            process.stdin.write(json.dumps(payload) + "\n")
            process.stdin.flush()
            line = process.stdout.readline()
            if not line:
                raise RuntimeError(
                    f"worker {slot} exited without a result"
                )
            results.append(json.loads(line))
    finally:
        try:
            process.stdin.close()
        except Exception:
            pass
        try:
            process.wait(timeout=10)
        except Exception:
            process.kill()


class _WorkerPool:
    """Persistent, per-slot ``mc_worker`` subprocesses.

    Keeping the processes alive amortizes Python startup, Numba import, and
    model-table loading across repeated Monte Carlo runs (the GUI and any
    caller that runs several batches in one process).
    """

    def __init__(self, workers, numba_root):
        self.workers = max(1, int(workers))
        self.numba_root = str(numba_root)
        self.processes = {}

    def _start(self, slot):
        env = dict(os.environ)
        core_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = (
            core_dir + os.pathsep + env.get("PYTHONPATH", "")
        ).rstrip(os.pathsep)
        env["RAMSTARS_NUMBA_CACHE"] = "1"
        env["NUMBA_CACHE_DIR"] = os.path.join(
            self.numba_root, f"worker-{slot}"
        )
        for key in (
            "NUMBA_NUM_THREADS", "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        ):
            env[key] = "1"
        os.makedirs(env["NUMBA_CACHE_DIR"], exist_ok=True)
        return subprocess.Popen(
            _worker_command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=env,
        )

    def _close(self, process):
        if process is None:
            return
        try:
            process.stdin.close()
        except Exception:
            pass
        try:
            process.wait(timeout=2)
        except Exception:
            try:
                process.kill()
            except Exception:
                pass

    def process(self, slot):
        process = self.processes.get(slot)
        if process is not None and process.poll() is None:
            return process
        if process is not None:
            self._close(process)
        process = self._start(slot)
        self.processes[slot] = process
        return process

    def request(self, slot, payload):
        for _attempt in range(2):
            process = self.process(slot)
            try:
                process.stdin.write(json.dumps(payload) + "\n")
                process.stdin.flush()
                line = process.stdout.readline()
            except (BrokenPipeError, OSError, ValueError):
                line = ""
            if line:
                return json.loads(line)
            self._close(process)
            self.processes.pop(slot, None)
        raise RuntimeError(f"worker {slot} exited without a result")

    def close(self):
        for process in list(self.processes.values()):
            self._close(process)
        self.processes.clear()


_WORKER_POOLS = {}
_WORKER_POOL_LOCK = threading.Lock()


def shutdown_workers():
    """Close persistent Monte Carlo worker processes."""
    with _WORKER_POOL_LOCK:
        pools = list(_WORKER_POOLS.values())
        _WORKER_POOLS.clear()
    for pool in pools:
        pool.close()


atexit.register(shutdown_workers)


def _get_worker_pool(workers, numba_root):
    with _WORKER_POOL_LOCK:
        pool = _WORKER_POOLS.get((int(workers), str(numba_root)))
        if pool is None:
            pool = _WorkerPool(workers, numba_root)
            _WORKER_POOLS[(int(workers), str(numba_root))] = pool
        return pool


def _run_isolated_workers(runs, workers, reuse=True):
    """Run each worker in a clean Python process with a private cache dir.

    ``reuse=True`` keeps the worker processes alive in a module-level pool so
    repeated Monte Carlo batches skip process/Numba/model start-up.
    """
    cache_root = os.environ.get(
        "RAMSTARS_WORKER_MODEL_CACHE_ROOT",
        os.path.expanduser("~/.cache/RamSTARS/6dof_worker_models"),
    )
    numba_root = os.environ.get(
        "NUMBA_CACHE_DIR",
        os.path.expanduser("~/.cache/RamSTARS/numba_workers"),
    )
    # If a caller supplied an explicit stage-cache directory, use it as the
    # parent of the worker-local model caches.
    explicit = next(
        (run.cache_dir for run in runs if run.cache_dir), None
    )
    if explicit:
        cache_root = explicit
    tasks = [[] for _ in range(workers)]
    for index, run in enumerate(runs):
        tasks[index % workers].append(run)

    if not reuse:
        results = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    _worker_subprocess, slot, tasks[slot], cache_root,
                    numba_root, results,
                )
                for slot in range(workers)
                if tasks[slot]
            ]
            for future in futures:
                future.result()
        results.sort(key=lambda row: row["run_id"])
        return results

    pool = _get_worker_pool(workers, numba_root)
    results = []
    errors = []

    def _process_slot(slot):
        model_cache_dir = os.path.join(cache_root, f"worker-{slot}")
        if any(run.use_cache for run in tasks[slot]):
            os.makedirs(model_cache_dir, exist_ok=True)
        for run in tasks[slot]:
            payload = asdict(run)
            payload["cache_dir"] = (
                model_cache_dir if run.use_cache else None
            )
            try:
                results.append(pool.request(slot, payload))
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
                try:
                    replacement = _one_run(run)
                    replacement["error"] = (
                        f"worker fallback: {exc}; "
                        + str(replacement.get("error", ""))
                    )
                    results.append(replacement)
                except Exception as exc2:  # noqa: BLE001
                    results.append({
                        "run_id": run.run_id,
                        "ok": False,
                        "error": f"worker + fallback failed: {exc2}",
                    })

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(_process_slot, slot)
            for slot in range(workers)
            if tasks[slot]
        ]
        for future in futures:
            future.result()
    results.sort(key=lambda row: row.get("run_id", 0))
    if errors and not results:
        raise RuntimeError(f"all Monte Carlo workers failed: {errors[0]}")
    return results


def _robust_flags(results):
    """Return run ids whose result is a strong robust-statistics outlier."""
    usable = [row for row in results if row.get("ok")]
    if len(usable) < 20:
        return set()
    flags = set()
    checks = (
        ("apogee_agl_m", 8.0, 500.0),
        ("max_speed_m_s", 8.0, 20.0),
        ("booster_apogee_agl_m", 8.0, 100.0),
        ("separation_agl_m", 8.0, 100.0),
    )
    for key, z_limit, absolute_limit in checks:
        values = np.asarray([row[key] for row in usable], dtype=float)
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        scale = max(1.4826 * mad, 1e-9)
        for row in usable:
            value = float(row[key])
            if (
                abs(value - median) > absolute_limit
                and abs(value - median) / scale > z_limit
            ):
                flags.add(int(row["run_id"]))
    return flags


def _repair_outliers(results, runs):
    """Re-run robust outliers sequentially and replace the bad worker result."""
    by_id = {run.run_id: run for run in runs}
    flags = _robust_flags(results)
    if not flags:
        return results, 0
    repaired = 0
    for index, row in enumerate(results):
        run_id = int(row.get("run_id", -1))
        if run_id not in flags or run_id not in by_id:
            continue
        replacement = _one_run(by_id[run_id])
        if replacement.get("ok"):
            replacement["repaired"] = True
            results[index] = replacement
            repaired += 1
    return results, repaired


def run_monte_carlo(runs, workers=None, warmup=True, validate_outliers=True,
                    reuse_workers=True):
    """Run sampled cases in isolated Python worker processes.

    Parallel workers are separate ``python -m ramstars_6dof.mc_worker``
    processes.  Each worker gets its own Numba cache directory and its own
    stage-model cache directory, so no JIT or model cache is initialized
    concurrently with another worker.  ``reuse_workers`` keeps those
    processes alive for subsequent batches.
    """
    if not runs:
        return []
    workers = int(workers or min(os.cpu_count() or 1, len(runs)))
    workers = max(1, min(workers, len(runs)))
    if workers == 1:
        results = [_one_run(run) for run in runs]
    else:
        results = _run_isolated_workers(
            runs, workers, reuse=bool(reuse_workers)
        )
    if validate_outliers and workers > 1 and len(results) >= 20:
        results, _ = _repair_outliers(results, runs)
    return results


def summarize(results):
    ok = [row for row in results if row.get("ok")]
    if not ok:
        return {"ok": 0, "failed": len(results)}
    summary = {"ok": len(ok), "failed": len(results) - len(ok)}
    for key in (
        "apogee_agl_m", "apogee_time_s", "max_speed_m_s", "max_mach",
        "separation_agl_m", "booster_apogee_agl_m",
        "landing_agl_m", "landing_downrange_m", "landing_time_s",
        "landing_speed_m_s", "landing_x_m", "landing_y_m",
    ):
        values = np.array(
            [row.get(key, np.nan) for row in ok], dtype=float
        )
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        summary[key] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }
    landed = [row for row in ok if row.get("landed")]
    summary["landed"] = len(landed)
    if landed:
        xs = np.array(
            [row.get("landing_x_m", np.nan) for row in landed], dtype=float
        )
        ys = np.array(
            [row.get("landing_y_m", np.nan) for row in landed], dtype=float
        )
        mask = np.isfinite(xs) & np.isfinite(ys)
        if np.any(mask):
            xs = xs[mask]
            ys = ys[mask]
            mean_x = float(np.mean(xs))
            mean_y = float(np.mean(ys))
            radii = np.hypot(xs - mean_x, ys - mean_y)
            summary["landing_mean_x_m"] = mean_x
            summary["landing_mean_y_m"] = mean_y
            summary["landing_radius_95_m"] = float(
                np.percentile(radii, 95)
            )
    return summary


def write_csv(path, results):
    if not results:
        return
    fields = []
    seen = set()
    for row in results:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(results)
