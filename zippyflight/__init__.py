"""ZippyFlight: compiled ascent 6DOF with a RocketPy-compatible facade."""

from .analysis import (
    FlightData,
    from_compiled_flight,
    from_dataset,
    from_monte_carlo_csv,
    from_result,
    from_rocketpy,
)
from .cache import AscentModelCache
from .diagnostics import (
    landing_fields,
    model_signature,
    parse_trace,
    trajectory_signature,
    trajectory_trace,
)
from .flight import CompiledFlight
from .flight_dataset import read_dataset, read_end_times, write_dataset
from .model import AscentModel
from .monte_carlo import (
    MonteCarloRun,
    run_monte_carlo,
    sample_runs,
    shutdown_workers,
    summarize,
    write_csv,
)
from .phases import (
    ParachuteSpec,
    PhaseSpec,
    build_recovery_phases,
    disperse_parachutes,
    run_phases,
)
from .result import AscentResult
from .run import find_aero_surface, simulate_ascent
from .stages import (
    StagedFlightResult,
    simulate_single_stage,
    simulate_staged_branches,
)

__all__ = [
    "AscentModel",
    "AscentModelCache",
    "AscentResult",
    "CompiledFlight",
    "FlightData",
    "MonteCarloRun",
    "ParachuteSpec",
    "PhaseSpec",
    "StagedFlightResult",
    "build_recovery_phases",
    "disperse_parachutes",
    "find_aero_surface",
    "from_compiled_flight",
    "from_dataset",
    "from_monte_carlo_csv",
    "from_result",
    "from_rocketpy",
    "landing_fields",
    "model_signature",
    "parse_trace",
    "read_dataset",
    "read_end_times",
    "run_monte_carlo",
    "run_phases",
    "sample_runs",
    "shutdown_workers",
    "simulate_ascent",
    "simulate_single_stage",
    "simulate_staged_branches",
    "summarize",
    "trajectory_signature",
    "trajectory_trace",
    "write_csv",
    "write_dataset",
]

__version__ = "0.2.0"
