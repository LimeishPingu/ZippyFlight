"""ZippyFlight: compiled ascent 6DOF with a RocketPy-compatible facade."""

from .flight import CompiledFlight
from .model import AscentModel
from .phases import PhaseSpec, run_phases
from .result import AscentResult
from .run import find_aero_surface, simulate_ascent

__all__ = [
    "AscentModel",
    "AscentResult",
    "CompiledFlight",
    "PhaseSpec",
    "find_aero_surface",
    "run_phases",
    "simulate_ascent",
]

__version__ = "0.1.0"
