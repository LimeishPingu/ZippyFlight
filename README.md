# ZippyFlight

ZippyFlight is the standalone compiled ascent 6DOF kernel extracted from
RamSTARS, with a small RocketPy-compatible facade.

It is intended as a fast ascent/staging engine, not as a complete replacement
for RocketPy.

## Install

```bash
python -m pip install -e .
```

Numba is optional:

```bash
python -m pip install -e '.[numba]'
```

## Facade usage

```python
from zippyflight import CompiledFlight

flight = CompiledFlight(
    rocket=rocket,
    environment=environment,
    rail_length=5.0,
    inclination=85.0,
    heading=0.0,
    max_time=60.0,
    dt=0.005,
)

print(flight.apogee)
print(flight.max_speed)
print(flight.z(10.0))
print(flight.events)
```

`CompiledFlight` exposes the common ascent-flight surface used by RocketPy
callers:

```text
time
solution
solution_array
t_final
apogee
apogee_time
apogee_state
max_speed
max_mach_number
out_of_rail_time
out_of_rail_state
events
z()
speed()
mach_number()
acceleration()
dynamic_pressure()
angle_of_attack()
angle_of_sideslip()
attitude_vector_x/y/z()
stream_velocity_x/y/z()
static_margin()
```

## Direct engine usage

```python
from zippyflight import find_aero_surface, simulate_ascent

surface = find_aero_surface(rocket)
result = simulate_ascent(
    environment,
    rocket,
    aero_surface=surface,
    rail_inclination_deg=85.0,
    rail_length_m=5.0,
    time_end_s=60.0,
    dt_s=0.005,
)
```

## Scope

Implemented:

- rigid-body ascent 6DOF
- mass/inertia/thrust tables
- altitude-varying gravity
- ISA/MSIS-compatible RocketPy environment sampling
- 7-D drag surface sampling
- fin roll/stall, Price & Woods, body-vortex, Hoult vortex,
  vortex-lattice loads
- root-crossing apogee/altitude/ground events
- parachute recovery phases
- model, trajectory, and time-step diagnostics

Not yet a full RocketPy replacement:

- full RocketPy stochastic/sensitivity API
- complete parachute opening-shock model
- controller/sensor parity
- full multi-stage automation outside the phase/stage helpers
- every RocketPy post-processing property and plotting API

## License

This package is intended to be distributed under the MIT license.  It uses
RocketPy for model construction and validation; RocketPy is MIT licensed.
