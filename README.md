# ZippyFlight
I am impatient and want my sims zippy. Ergo....

ZippyFlight is the standalone compiled ascent 6DOF kernel designed for high-performance, high speed batch runs of ascent & descent, with a small RocketPy-compatible facade.

It is intended as a fast flight engine, not as a complete replacement for RocketPy.

## Install

```bash
python -m pip install -e .
```

Numba is optional, but required for any speed improvements!
```bash
python -m pip install -e '.[numba]'
```

## Facade usage

```python
from zippyflight import CompiledFlight, ParachuteSpec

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

Pass parachutes to fly recovery and expose landing metrics:

```python
flight = CompiledFlight(
    rocket=rocket,
    environment=environment,
    max_time=120.0,
    dt=0.01,
    parachutes=[
        ParachuteSpec(name="drogue", cd_s=0.03, trigger="apogee"),
        ParachuteSpec(name="main", cd_s=4.0, trigger=457.2),
    ],
)

print(flight.landed, flight.landing_agl)
print(flight.landing_time, flight.landing_x, flight.landing_y)
print(flight.deployments)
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

## Analysis layer

`zippyflight.analysis` wraps compiled results, compressed datasets, and Monte
Carlo trace rows in a RocketPy-style `FlightData` object.

```python
from zippyflight import from_compiled_flight

data = from_compiled_flight(flight)

print(data.apogee)
print(data.z(10.0), data.speed(10.0))
print(data.mach_number(10.0))
print(data.dynamic_pressure(10.0))
print(data.angle_of_attack(10.0))
print(data.events, data.landed)

checks = data.analyze()
print(checks["summary"])
print(checks["series"]["drag_force_n"])
```

`FlightData` exposes the common RocketPy `Flight` surface:

```text
time / solution / solution_array / t_initial / t_final
apogee / apogee_agl / apogee_time / apogee_state
max_speed / max_mach_number
out_of_rail_time / out_of_rail_state
z() / altitude() / speed() / velocity()
mach_number() / dynamic_pressure()
angle_of_attack() / acceleration()
events / deployments / landed / landing_*
```

`analyze()` adds:

```text
dynamic pressure, drag force, Reynolds number
CNalpha, static margin (cal and m), pitch/yaw frequency
roll resonance p/omega_n
pitch/yaw damping (envelope, and Cmq model when supplied)
landing position, downrange, bearing, speed, landed
```

Load other sources with:

```python
from zippyflight import (
    from_dataset, from_monte_carlo_csv, from_result, from_rocketpy,
)

data = from_dataset("flights.npz", run_index=0, model=model)
data = from_monte_carlo_csv("mc_results.csv", run_index=0, model=model)
data = from_rocketpy(rocketpy_flight)   # compare RocketPy directly
```

## Staged / single-stage simulation

The RamSTARS ORK path is available when `ork_importer` is on `PYTHONPATH`:

```python
from zippyflight import simulate_single_stage, simulate_staged_branches

single = simulate_single_stage("rocket.ork", dt_s=0.01, max_time_s=120.0)
staged = simulate_staged_branches("two_stage.ork", dt_s=0.02)
```

These support recovery dispersion, landing fields, and the same
`three_dof` recovery path as RamSTARS.  Without `ork_importer` the
`CompiledFlight` facade remains fully usable with RocketPy objects.

## Compressed datasets

```python
from zippyflight import read_dataset, write_dataset

write_dataset(
    "flights.npz", block, times, channels,
    method="zfp", tolerance=1e-3,
)
block, times, channels = read_dataset("flights.npz")
```

Datasets store a dense `(runs, times, channels)` float32 block with zfp or
piecewise Chebyshev compression and optional per-run end times.

## Scope

Implemented:

- rigid-body ascent 6DOF
- full 3x3 inertia, inertia derivatives, and generalized mass terms
- single-stage and staged flights (ORK path when `ork_importer` is present)
- parachute recovery, fine-step deployment transient, 3-DOF descent
- recovery dispersion and landing position/time/speed
- mass/inertia/thrust tables
- altitude-varying gravity
- ISA/MSIS-compatible RocketPy environment sampling
- 7-D drag surface sampling
- fin roll/stall, Price & Woods, body-vortex, Hoult vortex,
  vortex-lattice loads
- root-crossing apogee/altitude/ground and deployment events
- compressed flight datasets (zfp / piecewise Chebyshev)
- Monte Carlo runner, traces, landing fields
- RocketPy-style analysis facade

Not yet a full RocketPy replacement:

- full RocketPy stochastic/sensitivity API
- complete parachute opening-shock model
- controller/sensor parity
- every RocketPy post-processing property and plotting API

## License

This package is intended to be distributed under the MIT license.  It uses
RocketPy for model construction and validation; RocketPy is MIT licensed.
