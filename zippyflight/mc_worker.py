"""Isolated subprocess worker for compiled Monte Carlo samples.

The parent selects ``NUMBA_CACHE_DIR`` and the stage-model cache directory
before this module imports the compiled kernel.  Tasks and results are JSON
lines on stdin/stdout.
"""

from __future__ import annotations

import json
import os
import sys

from .cache import AscentModelCache
from .diagnostics import (
    dump_model, landing_fields, model_signature, trajectory_signature,
    trajectory_trace,
)


def _result(run_id, error="", **values):
    result = {
        "run_id": int(run_id),
        "apogee_agl_m": float("nan"),
        "apogee_time_s": float("nan"),
        "max_speed_m_s": float("nan"),
        "max_mach": float("nan"),
        "separation_time_s": float("nan"),
        "separation_agl_m": float("nan"),
        "booster_apogee_agl_m": float("nan"),
        "landing_x_m": float("nan"),
        "landing_y_m": float("nan"),
        "landing_z_m": float("nan"),
        "landing_agl_m": float("nan"),
        "landing_time_s": float("nan"),
        "landing_downrange_m": float("nan"),
        "landing_bearing_deg": float("nan"),
        "landing_speed_m_s": float("nan"),
        "landed": False,
        "single_stage": False,
        "ok": False,
        "error": error,
    }
    result.update(values)
    return result


def _run(payload):
    # Imported only after the parent has set NUMBA_CACHE_DIR.
    from .stages import simulate_staged_branches

    run_id = payload["run_id"]
    try:
        cache = (
            AscentModelCache(directory=payload.get("cache_dir"))
            if payload.get("use_cache", True) else False
        )
        result = simulate_staged_branches(
            payload["ork_path"],
            elevation_m=float(payload["elevation_m"]),
            method=str(payload["method"]),
            separation="burnout",
            sustainer_ignition_delay_s=float(payload["ignition_delay_s"]),
            max_time_s=float(payload["max_time_s"]),
            dt_s=float(payload["dt_s"]),
            rail_inclination_deg=float(payload["inclination_deg"]),
            rail_heading_deg=float(payload["heading_deg"]),
            rail_length_m=float(payload["rail_length_m"]),
            mass_scale=float(payload["mass_scale"]),
            thrust_scale=float(payload["thrust_scale"]),
            cd_scale=float(payload["cd_scale"]),
            cg_offset_m=float(payload.get("cg_offset_m", 0.0)),
            fin_cant_deg=payload.get("fin_cant_deg"),
            local_skin_friction=payload.get("local_skin_friction"),
            skin_friction_model=payload.get("skin_friction_model"),
            k_roughness_m=payload.get("k_roughness_m"),
            drag_scale=float(payload.get("drag_scale", 1.0)),
            drag_alpha_deg=float(payload.get("drag_alpha_deg", 2.0)),
            roll_model=payload.get("roll_model"),
            roll_3d_factor=payload.get("roll_3d_factor"),
            nozzle_exit_diameter_m=payload.get(
                "nozzle_exit_diameter_m"
            ),
            wind_u_offset_m_s=float(payload.get("wind_u_offset_m_s", 0.0)),
            wind_v_offset_m_s=float(payload.get("wind_v_offset_m_s", 0.0)),
            wind_profile=payload.get("wind_profile"),
            wind_profile_altitude_ref=payload.get(
                "wind_profile_altitude_ref", "agl"
            ),
            wind_profile_mode=payload.get("wind_profile_mode", "offset"),
            recovery_dt_s=float(payload.get("recovery_dt_s", 0.2)),
            recovery_cd_scale=float(
                payload.get("recovery_cd_scale", 1.0)
            ),
            recovery_lag_offset_s=float(
                payload.get("recovery_lag_offset_s", 0.0)
            ),
            recovery_inflation_scale=float(
                payload.get("recovery_inflation_scale", 1.0)
            ),
            recovery_altitude_offset_m=float(
                payload.get("recovery_altitude_offset_m", 0.0)
            ),
            cache=cache,
        )
        dump_dir = os.environ.get("RAMSTARS_MC_MODEL_DUMP")
        if dump_dir:
            os.makedirs(dump_dir, exist_ok=True)
            dump_model(
                os.path.join(
                    dump_dir, f"stack-{run_id}-{os.getpid()}.npz"
                ),
                result.stack_model,
            )
        separation_state = result.separation_state
        single_stage = bool(getattr(result, "single_stage", False))
        separation_agl = (
            float("nan") if single_stage
            else float(
                separation_state[2] - float(payload["elevation_m"])
            )
        )
        booster_apogee = (
            float("nan") if single_stage
            else float(result.booster_result.apogee)
        )
        return _result(
            run_id,
            apogee_agl_m=float(result.result.apogee),
            apogee_time_s=float(result.result.apogee_time),
            max_speed_m_s=float(result.result.max_speed),
            max_mach=float(result.result.max_mach_number),
            separation_time_s=float(result.separation_time_s),
            separation_agl_m=separation_agl,
            booster_apogee_agl_m=booster_apogee,
            mass_scale=float(payload["mass_scale"]),
            thrust_scale=float(payload["thrust_scale"]),
            cd_scale=float(payload["cd_scale"]),
            inclination_deg=float(payload["inclination_deg"]),
            heading_deg=float(payload["heading_deg"]),
            rail_length_m=float(payload["rail_length_m"]),
            recovery_cd_scale=float(
                payload.get("recovery_cd_scale", 1.0)
            ),
            recovery_lag_offset_s=float(
                payload.get("recovery_lag_offset_s", 0.0)
            ),
            recovery_inflation_scale=float(
                payload.get("recovery_inflation_scale", 1.0)
            ),
            recovery_altitude_offset_m=float(
                payload.get("recovery_altitude_offset_m", 0.0)
            ),
            **landing_fields(
                result, float(payload["elevation_m"])
            ),
            single_stage=bool(single_stage),
            wind_u_offset_m_s=float(payload.get("wind_u_offset_m_s", 0.0)),
            wind_v_offset_m_s=float(payload.get("wind_v_offset_m_s", 0.0)),
            model_signature=model_signature(result.sustainer_model),
            stack_signature=model_signature(result.stack_model),
            trajectory_signature=trajectory_signature(result),
            trace=(
                trajectory_trace(
                    result,
                    every=int(payload.get("trace_every", 50)),
                    include_state=bool(payload.get("trace_states", False)),
                )
                if payload.get("trace") else None
            ),
            ok=True,
        )
    except Exception as exc:
        return _result(
            run_id,
            error=f"{type(exc).__name__}: {exc}",
        )


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            output = _run(payload)
        except Exception as exc:
            output = _result(
                -1, error=f"payload/{type(exc).__name__}: {exc}"
            )
        sys.stdout.write(json.dumps(output, allow_nan=True) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
