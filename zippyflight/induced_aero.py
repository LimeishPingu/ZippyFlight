#!/usr/bin/env python3
"""Induced aerodynamic loads for roll-orientation coupling.

This module implements the harmonic form used by Price & Woods (NASA
CR-95054) and a separate body-vortex harmonic contribution.

The internal body-axis convention matches the rest of RamSTARS' fin/roll
code (and RocketPy's 6-DOF convention):

    x = normal / yaw axis
    y = side / pitch axis
    z = axial / roll axis

So the force vector is ``(F_x, F_y, F_z) = (normal, side, axial)`` and the
moment vector is ``(M_x, M_y, M_z) = (yaw, pitch, roll)``.  This is the same
mapping used by RocketPy's ``M1, M2, M3`` fin loads: a fin normal force at an
axial CP produces ``M2`` (pitch), while a fin side force produces ``M1``
(yaw).

Price & Woods write the induced terms as::

    C_X = ... + C_Xi(alpha_T, M) * sin(N/2 * phi)
    C_Y = ... + C_Yi(alpha_T, M) * sin(N * phi)
    C_N = ... + C_Ni(alpha_T, M) * sin(N/2 * phi)
    C_l = ... + C_li(alpha_T, M) * sin(N * phi)
    C_m = ... + C_mi(alpha_T, M) * sin(N/2 * phi)
    C_n = ... + C_ni(alpha_T, M) * sin(N * phi)

The amplitudes may be supplied as constants, callables, or tables.  They are
intentionally separate from the principal CP/CNalpha model: add the resulting
:class:`AeroLoad` to the existing aerodynamic load.

Amplitude table format
----------------------
A table may be a dictionary with::

    {
        "alpha_deg": [0, 2, 4, ...],
        "mach": [0.3, 0.6, 0.9, ...],       # optional for 1-D tables
        "values": [[...], [...], ...]       # shape (len(alpha), len(mach))
    }

or a callable ``f(alpha_deg, mach) -> float``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np


@dataclass
class AeroLoad:
    """A dimensional aerodynamic force/moment increment."""

    force_body: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=float)
    )
    moment_body: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=float)
    )
    coefficients: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.force_body = np.asarray(self.force_body, dtype=float).reshape(3)
        self.moment_body = np.asarray(self.moment_body, dtype=float).reshape(3)

    def __add__(self, other: "AeroLoad") -> "AeroLoad":
        if not isinstance(other, AeroLoad):
            return NotImplemented
        merged = dict(self.coefficients)
        for key, value in other.coefficients.items():
            merged[key] = merged.get(key, 0.0) + float(value)
        diagnostics = dict(self.diagnostics)
        diagnostics.update(other.diagnostics)
        return AeroLoad(
            force_body=self.force_body + other.force_body,
            moment_body=self.moment_body + other.moment_body,
            coefficients=merged,
            diagnostics=diagnostics,
        )

    def __iadd__(self, other: "AeroLoad") -> "AeroLoad":
        result = self + other
        self.force_body = result.force_body
        self.moment_body = result.moment_body
        self.coefficients = result.coefficients
        self.diagnostics = result.diagnostics
        return self

    def copy(self) -> "AeroLoad":
        return AeroLoad(
            force_body=self.force_body.copy(),
            moment_body=self.moment_body.copy(),
            coefficients=dict(self.coefficients),
            diagnostics=dict(self.diagnostics),
        )

    @classmethod
    def from_coefficients(
        cls,
        coefficients: Mapping[str, float],
        q: float,
        ref_area: float,
        ref_length: float,
        *,
        diagnostics: Mapping[str, Any] | None = None,
    ) -> "AeroLoad":
        """Build a load from Price & Woods coefficient names.

        ``CX`` is axial force, ``CY`` side force, ``CN`` normal force;
        ``Cl`` roll, ``Cm`` pitch, ``Cn`` yaw.
        """
        q = max(float(q), 0.0)
        area = max(float(ref_area), 1e-12)
        length = max(float(ref_length), 1e-12)
        coeff = {str(k): float(v) for k, v in coefficients.items()}
        force = np.array([
            q * area * coeff.get("CN", 0.0),
            q * area * coeff.get("CY", 0.0),
            q * area * coeff.get("CX", 0.0),
        ], dtype=float)
        moment = np.array([
            q * area * length * coeff.get("Cn", 0.0),
            q * area * length * coeff.get("Cm", 0.0),
            q * area * length * coeff.get("Cl", 0.0),
        ], dtype=float)
        return cls(
            force_body=force,
            moment_body=moment,
            coefficients=coeff,
            diagnostics=dict(diagnostics or {}),
        )


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _interp_1d(x: float, xp, fp) -> float:
    xp = np.asarray(xp, dtype=float)
    fp = np.asarray(fp, dtype=float)
    if xp.size == 0 or fp.size == 0:
        return 0.0
    if xp.size == 1:
        return float(fp[0])
    return float(np.interp(float(x), xp, fp))


def _interp_2d(x: float, y: float, xp, yp, values) -> float:
    """Bilinear interpolation with clipped edges."""
    xp = np.asarray(xp, dtype=float)
    yp = np.asarray(yp, dtype=float)
    values = np.asarray(values, dtype=float)
    if values.ndim != 2:
        return 0.0
    if xp.size < 2 or yp.size < 2:
        return 0.0
    i = int(np.clip(np.searchsorted(xp, x) - 1, 0, xp.size - 2))
    j = int(np.clip(np.searchsorted(yp, y) - 1, 0, yp.size - 2))
    tx = _clip01((x - xp[i]) / (xp[i + 1] - xp[i]))
    ty = _clip01((y - yp[j]) / (yp[j + 1] - yp[j]))
    v00 = values[i, j]
    v10 = values[i + 1, j]
    v01 = values[i, j + 1]
    v11 = values[i + 1, j + 1]
    return float(
        (1.0 - tx) * (1.0 - ty) * v00
        + tx * (1.0 - ty) * v10
        + (1.0 - tx) * ty * v01
        + tx * ty * v11
    )


def evaluate_amplitude(spec: Any, alpha_deg: float, mach: float) -> float:
    """Evaluate a constant, callable, or tabulated harmonic amplitude."""
    if spec is None:
        return 0.0
    if callable(spec):
        try:
            return float(spec(float(alpha_deg), float(mach)))
        except TypeError:
            return float(spec(float(alpha_deg)))
    if isinstance(spec, Mapping):
        if "value" in spec:
            return float(spec["value"])
        if "amplitude" in spec:
            return evaluate_amplitude(spec["amplitude"], alpha_deg, mach)
        if "values" in spec:
            values = spec["values"]
            alpha = spec.get("alpha_deg")
            mach_axis = spec.get("mach")
            if alpha is None:
                return 0.0
            if mach_axis is None:
                return _interp_1d(float(alpha_deg), alpha, values)
            return _interp_2d(
                float(alpha_deg), float(mach), alpha, mach_axis, values
            )
    return float(spec)


class PriceWoodsHarmonics:
    """Price & Woods induced harmonic coefficients.

    Only the induced terms are returned.  The principal coefficients are
    supplied by the existing CP/CNalpha/body model.
    """

    def __init__(
        self,
        amplitudes: Mapping[str, Any] | None = None,
        cos_amplitudes: Mapping[str, Any] | None = None,
        *,
        n_fins: int = 4,
        phase_deg: float = 0.0,
    ):
        self.n_fins = max(int(n_fins), 1)
        self.amplitudes = dict(amplitudes or {})
        self.cos_amplitudes = dict(cos_amplitudes or {})
        self.phase_rad = math.radians(float(phase_deg or 0.0))

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None, n_fins: int = 4):
        if not cfg:
            return None
        if isinstance(cfg, Mapping) and "json" in cfg:
            return cls.from_json(cfg["json"])
        if isinstance(cfg, Mapping) and "amplitudes" in cfg:
            amplitudes = dict(cfg.get("amplitudes") or {})
            cos_amplitudes = dict(cfg.get("cos_amplitudes") or {})
            return cls(
                amplitudes, cos_amplitudes,
                n_fins=int(cfg.get("n_fins", n_fins) or n_fins),
                phase_deg=float(cfg.get("phase_deg", 0.0) or 0.0),
            )
        amplitudes = {}
        cos_amplitudes = {}
        for key in ("CX", "CY", "CN", "Cl", "Cm", "Cn"):
            if key in cfg:
                amplitudes[key] = cfg[key]
            cos_key = f"{key}_cos"
            if cos_key in cfg:
                cos_amplitudes[key] = cfg[cos_key]
        phase = float(cfg.get("phase_deg", 0.0) or 0.0)
        if not amplitudes and not cos_amplitudes:
            return None
        return cls(
            amplitudes, cos_amplitudes,
            n_fins=n_fins, phase_deg=phase,
        )

    @classmethod
    def from_json(cls, path: str | Path):
        """Load a fitted amplitude table produced by the Aerobee fit script."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        amplitudes = data.get("amplitudes") or data.get("price_woods", {})
        if not amplitudes:
            return None
        return cls(
            amplitudes,
            n_fins=int(data.get("n_fins", 4) or 4),
            phase_deg=float(data.get("phase_deg", 0.0) or 0.0),
        )

    def amplitude(self, key: str, alpha_deg: float, mach: float) -> float:
        return evaluate_amplitude(
            self.amplitudes.get(key, 0.0), alpha_deg, mach
        )

    def cos_amplitude(self, key: str, alpha_deg: float, mach: float) -> float:
        return evaluate_amplitude(
            self.cos_amplitudes.get(key, 0.0), alpha_deg, mach
        )

    def evaluate_coefficients(
        self,
        alpha_deg: float,
        beta_deg: float,
        mach: float,
        phi_rad: float,
    ) -> dict[str, float]:
        """Return the six induced coefficients at one flight state."""
        del beta_deg  # kept for interface parity with future tables
        n = float(self.n_fins)
        half = n * 0.5
        full_phase = n * float(phi_rad) + self.phase_rad
        half_phase = half * float(phi_rad) + self.phase_rad
        sin_full = math.sin(full_phase)
        cos_full = math.cos(full_phase)
        sin_half = math.sin(half_phase)
        cos_half = math.cos(half_phase)

        def value(key: str, sin_term: float, cos_term: float) -> float:
            return (
                self.amplitude(key, alpha_deg, mach) * sin_term
                + self.cos_amplitude(key, alpha_deg, mach) * cos_term
            )

        return {
            "CX": value("CX", sin_half, cos_half),
            "CY": value("CY", sin_full, cos_full),
            "CN": value("CN", sin_half, cos_half),
            "Cl": value("Cl", sin_full, cos_full),
            "Cm": value("Cm", sin_half, cos_half),
            "Cn": value("Cn", sin_full, cos_full),
        }

    def evaluate_load(
        self,
        alpha_deg: float,
        beta_deg: float,
        mach: float,
        phi_rad: float,
        q: float,
        ref_area: float,
        ref_length: float,
    ) -> AeroLoad:
        coeff = self.evaluate_coefficients(
            alpha_deg, beta_deg, mach, phi_rad
        )
        return AeroLoad.from_coefficients(
            coeff, q, ref_area, ref_length,
            diagnostics={"model": "price_woods", "n_fins": self.n_fins},
        )


class BodyVortexModel:
    """Body-vortex harmonic side-force/yaw/pitch term.

    This is the body contribution to the Price & Woods induced terms.  Use
    measured or CFD-derived amplitudes for the actual configuration; the
    default amplitudes are zero.

    The body term follows the same symmetry rules as the fin term:

        CY, Cn : sin(N * phi)
        CN, Cm : sin(N/2 * phi)
    """

    def __init__(
        self,
        amplitudes: Mapping[str, Any] | None = None,
        cos_amplitudes: Mapping[str, Any] | None = None,
        *,
        n_fins: int = 4,
        phase_deg: float = 0.0,
    ):
        self.n_fins = max(int(n_fins), 1)
        self.amplitudes = dict(amplitudes or {})
        self.cos_amplitudes = dict(cos_amplitudes or {})
        self.phase_rad = math.radians(float(phase_deg or 0.0))

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None, n_fins: int = 4):
        if not cfg:
            return None
        amplitudes = {}
        cos_amplitudes = {}
        for key in ("CY", "CN", "Cm", "Cn"):
            if key in cfg:
                amplitudes[key] = cfg[key]
            cos_key = f"{key}_cos"
            if cos_key in cfg:
                cos_amplitudes[key] = cfg[cos_key]
        phase = float(cfg.get("phase_deg", 0.0) or 0.0)
        if not amplitudes and not cos_amplitudes:
            return None
        return cls(
            amplitudes, cos_amplitudes,
            n_fins=n_fins, phase_deg=phase,
        )

    def evaluate_coefficients(
        self,
        alpha_deg: float,
        beta_deg: float,
        mach: float,
        phi_rad: float,
    ) -> dict[str, float]:
        del beta_deg
        n = float(self.n_fins)
        half = n * 0.5
        full_phase = n * float(phi_rad) + self.phase_rad
        half_phase = half * float(phi_rad) + self.phase_rad
        sin_full, cos_full = math.sin(full_phase), math.cos(full_phase)
        sin_half, cos_half = math.sin(half_phase), math.cos(half_phase)

        def value(key: str, sin_term: float, cos_term: float) -> float:
            return (
                evaluate_amplitude(
                    self.amplitudes.get(key, 0.0), alpha_deg, mach
                ) * sin_term
                + evaluate_amplitude(
                    self.cos_amplitudes.get(key, 0.0), alpha_deg, mach
                ) * cos_term
            )

        return {
            "CY": value("CY", sin_full, cos_full),
            "CN": value("CN", sin_half, cos_half),
            "Cm": value("Cm", sin_half, cos_half),
            "Cn": value("Cn", sin_full, cos_full),
        }

    def evaluate_load(
        self,
        alpha_deg: float,
        beta_deg: float,
        mach: float,
        phi_rad: float,
        q: float,
        ref_area: float,
        ref_length: float,
    ) -> AeroLoad:
        coeff = self.evaluate_coefficients(
            alpha_deg, beta_deg, mach, phi_rad
        )
        return AeroLoad.from_coefficients(
            coeff, q, ref_area, ref_length,
            diagnostics={"model": "body_vortex", "n_fins": self.n_fins},
        )
