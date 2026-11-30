"""RocketPy-compatible drag surface for the compiled 6DOF kernel.

RocketPy exposes drag as a seven-input function:

    alpha, beta, mach, reynolds, pitch_rate, yaw_rate, roll_rate

The current RamSTARS drag models are either Mach-only or, when local skin
friction is enabled, Mach and Reynolds-number dependent.  This module samples
that seven-input API into a compact Mach-by-log(Reynolds) surface so the
compiled kernel can reproduce it without calling a Python ``Function`` inside
Numba.

The table is stored as ``(n_reynolds, n_mach)`` so a lookup is two 1-D
interpolations: one over log(Reynolds) and one over Mach.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _call_drag(function, mach, reynolds):
    """Evaluate a RocketPy 7-D drag Function at the supplied conditions."""
    return float(function(
        0.0,
        0.0,
        float(mach),
        float(reynolds),
        0.0,
        0.0,
        0.0,
    ))


def _mach_only(function, mach):
    return float(function(float(mach)))


@dataclass(frozen=True)
class DragSurface:
    """Reduced 7-D drag surface used by the compiled kernel."""

    mach_grid: np.ndarray
    log_reynolds_grid: np.ndarray
    cd_power_on: np.ndarray
    cd_power_off: np.ndarray

    @classmethod
    def from_rocketpy(
        cls,
        rocket,
        mach_grid,
        *,
        n_reynolds: int = 16,
    ) -> "DragSurface":
        mach_grid = np.asarray(mach_grid, dtype=float)
        # Reynolds numbers encountered by RamSTARS range from roughly 1e3 at
        # high altitude to a few times 1e7 at sea level.  Sampling in log10
        # keeps the boundary-layer transition region well resolved.
        log_reynolds_grid = np.linspace(3.0, 9.0, max(int(n_reynolds), 4))
        cd_on = np.empty((log_reynolds_grid.size, mach_grid.size), dtype=float)
        cd_off = np.empty_like(cd_on)

        on_function = getattr(rocket, "power_on_drag_7d", None)
        off_function = getattr(rocket, "power_off_drag_7d", None)
        if on_function is None:
            on_function = getattr(rocket, "power_on_drag")
        if off_function is None:
            off_function = getattr(rocket, "power_off_drag")

        for i, log_re in enumerate(log_reynolds_grid):
            reynolds = 10.0 ** float(log_re)
            for j, mach in enumerate(mach_grid):
                try:
                    cd_on[i, j] = _call_drag(on_function, mach, reynolds)
                except TypeError:
                    cd_on[i, j] = _mach_only(
                        getattr(rocket, "power_on_drag"), mach
                    )
                try:
                    cd_off[i, j] = _call_drag(off_function, mach, reynolds)
                except TypeError:
                    cd_off[i, j] = _mach_only(
                        getattr(rocket, "power_off_drag"), mach
                    )

        # A failed or non-finite sample must not poison the whole table.  Fall
        # back to the 1-D Mach curve at that sample.
        cd_on_mach = np.asarray(
            [float(rocket.power_on_drag(m)) for m in mach_grid], dtype=float
        )
        cd_off_mach = np.asarray(
            [float(rocket.power_off_drag(m)) for m in mach_grid], dtype=float
        )
        bad_on = ~np.isfinite(cd_on)
        bad_off = ~np.isfinite(cd_off)
        if np.any(bad_on):
            cd_on[bad_on] = np.broadcast_to(cd_on_mach, cd_on.shape)[bad_on]
        if np.any(bad_off):
            cd_off[bad_off] = np.broadcast_to(cd_off_mach, cd_off.shape)[bad_off]

        return cls(
            mach_grid=mach_grid,
            log_reynolds_grid=log_reynolds_grid,
            cd_power_on=np.maximum(cd_on, 0.0),
            cd_power_off=np.maximum(cd_off, 0.0),
        )

    def at(self, mach: float, reynolds: float, *, powered: bool) -> float:
        """Python-side lookup matching the compiled kernel interpolation."""
        table = self.cd_power_on if powered else self.cd_power_off
        log_re = float(np.log10(max(float(reynolds), 1.0)))
        log_re = float(np.clip(
            log_re, self.log_reynolds_grid[0], self.log_reynolds_grid[-1]
        ))
        rows = np.array([
            np.interp(float(mach), self.mach_grid, row)
            for row in table
        ])
        return float(np.interp(
            log_re, self.log_reynolds_grid, rows
        ))
