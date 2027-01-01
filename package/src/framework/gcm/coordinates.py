"""Spectral coordinate systems for the 3-D GCM core (planet-agnostic).

Thin wrappers around ``dinosaur``'s spherical-harmonic grid and terrain-following
sigma vertical coordinate. These are the same for any planet — the discretisation
does not depend on which body is being simulated — so this module takes no
``BodyConstants``; body constants enter through the equations/physics-specs
(see ``gcm3d.specs`` / ``gcm3d.dynamics``).
"""

from __future__ import annotations
import numpy as np

from src.framework.gcm._dinosaur import (
    coordinate_systems,
    sigma_coordinates,
    spherical_harmonic,
)

# Named triangular truncations. T21 is the smoke/dev resolution; T42/T85 are for
# production runs.
_GRIDS = {
    "T10-32x32": lambda: spherical_harmonic.Grid(
        longitude_wavenumbers=11, total_wavenumbers=12, longitude_nodes=32, latitude_nodes=32
    ),
    "T21": spherical_harmonic.Grid.T21,     # 64×32   smoke/dev
    "T31": spherical_harmonic.Grid.T31,     # 96×48
    "T42": spherical_harmonic.Grid.T42,     # 128×64  default
    "T85": spherical_harmonic.Grid.T85,     # 256×128
    "T106": spherical_harmonic.Grid.T106,   # 320×160 high
    "T170": spherical_harmonic.Grid.T170,   # 512×256 ultra
}


def grid(truncation: str = "T42") -> spherical_harmonic.Grid:
    """Return the horizontal spectral ``Grid`` for a named triangular truncation.

    Parameters
    ----------
    truncation : {"T21", "T42", "T85"}
        Triangular spectral truncation. T21 for smoke tests, T42 default, T85
        for higher resolution.
    """
    try:
        return _GRIDS[truncation]()
    except KeyError:
        raise ValueError(
            f"unknown truncation {truncation!r}; expected one of {sorted(_GRIDS)}"
        ) from None


def coordinate_system(
    truncation: str = "T42",
    n_layers: int = 25,
    *,sigma_boundaries=None,
) -> coordinate_systems.CoordinateSystem:
    """Build a ``CoordinateSystem`` = spectral grid × sigma levels.

    Parameters
    ----------
    truncation : {"T21", "T42", "T85"}
        Horizontal spectral truncation (see :func:`grid`).
    n_layers : int
        Number of terrain-following sigma levels (p/p_s). Sigma
        coordinates rescale with surface pressure automatically — essential for
        bodies with large seasonal surface-pressure swings (e.g. Mars's CO2
        cycle moves ~25 % of the atmosphere).
    """
    if n_layers < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    if sigma_boundaries is None:
        vertical=sigma_coordinates.SigmaCoordinates.equidistant(n_layers)
    else:
        boundaries=np.asarray(sigma_boundaries,dtype=float)
        if (boundaries.shape!=(n_layers+1,) or not np.all(np.isfinite(boundaries)) or
            boundaries[0]!=0. or boundaries[-1]!=1. or np.any(np.diff(boundaries)<=0.)):
            raise ValueError('sigma boundaries must increase from zero to one and match n_layers')
        vertical=sigma_coordinates.SigmaCoordinates(boundaries)
    return coordinate_systems.CoordinateSystem(grid(truncation),vertical)
