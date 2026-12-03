#!/usr/bin/env python3
"""Smoke test for the ZippyFlight RocketPy-compatible analysis layer."""

from __future__ import annotations

import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAMSTARS = os.path.join(os.path.dirname(ROOT), "ramstars_v2", "core")
if RAMSTARS not in sys.path:
    sys.path.insert(0, RAMSTARS)
sys.path.insert(0, ROOT)

from ork_importer import build_rocketpy_objects, load_openrocket_config  # noqa: E402
from zippyflight import (  # noqa: E402
    CompiledFlight,
    ParachuteSpec,
    from_compiled_flight,
    from_dataset,
)
from zippyflight.flight_dataset import (  # noqa: E402
    ALL_CHANNEL_NAMES,
    build_block,
    write_dataset,
)


def main():
    ork = os.path.join(os.path.dirname(ROOT), "VCU30K_11_2_26.ork")
    if not os.path.exists(ork):
        print("skip: VCU30K ORK not available")
        return
    config = load_openrocket_config(ork)
    env, rocket, _ = build_rocketpy_objects(
        config, supersonic_method="rasaero"
    )
    flight = CompiledFlight(
        rocket=rocket,
        environment=env,
        max_time=120.0,
        dt=0.02,
        parachutes=[
            ParachuteSpec(name="main", cd_s=4.0, trigger=457.2),
        ],
    )
    assert flight.landed
    assert flight.landing_agl == 0.0
    assert flight.landing_time is not None
    assert flight.deployments

    data = from_compiled_flight(flight)
    assert data.apogee > env.elevation
    assert data.z(1.0) >= env.elevation
    assert data.speed(1.0) >= 0.0
    assert data.mach_number(1.0) >= 0.0
    assert data.dynamic_pressure(1.0) >= 0.0
    assert data.angle_of_attack(1.0) >= 0.0
    assert data.landed

    result = data.analyze()
    summary = result["summary"]
    for key in (
        "apogee_msl_m", "apogee_time_s", "max_speed_m_s", "max_mach",
        "max_dynamic_pressure_pa", "max_drag_force_n",
        "peak_roll_resonance", "landed", "landing_agl_m",
    ):
        assert key in summary, key
    for key in (
        "mach", "dynamic_pressure_pa", "drag_force_n", "cnalpha_per_rad",
        "static_margin_cal", "pitch_freq_hz", "roll_resonance_ratio",
    ):
        assert key in result["series"], key

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "flight.npz")
        block = build_block(
            [(flight.result.times, flight.result.states)],
            flight.result.times,
            [flight.model.launch_elevation_m],
            channels=ALL_CHANNEL_NAMES,
        )
        write_dataset(
            path, block, flight.result.times, ALL_CHANNEL_NAMES,
            end_times=[flight.result.times[-1]],
        )
        dataset = from_dataset(path, run_index=0, model=flight.model)
        assert dataset.times.shape[0] > 100
        assert abs(dataset.apogee - flight.apogee) < 1.0

    print("ZippyFlight analysis: OK")


if __name__ == "__main__":
    main()
