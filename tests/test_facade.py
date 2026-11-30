#!/usr/bin/env python3
"""Smoke test for the standalone RocketPy facade."""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAMSTARS = os.path.join(os.path.dirname(ROOT), "ramstars_v2", "core")
if RAMSTARS not in sys.path:
    sys.path.insert(0, RAMSTARS)
sys.path.insert(0, ROOT)

from ork_importer import build_rocketpy_objects, load_openrocket_config  # noqa: E402
from zippyflight import CompiledFlight  # noqa: E402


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
        rail_length=5.0,
        inclination=85.0,
        heading=0.0,
        max_time=60.0,
        dt=0.02,
    )
    assert flight.apogee > env.elevation
    assert flight.max_speed > 0.0
    assert flight.z(1.0) >= env.elevation
    assert flight.mach_number(1.0) >= 0.0
    assert flight.events is not None


if __name__ == "__main__":
    main()
    print("ZippyFlight facade: OK")
