"""Differentiable sampling between a Dinosaur grid and twelve HEALPix faces."""

from dataclasses import dataclass
from importlib import import_module

import numpy as np

from src.framework.gcm._dinosaur import jnp


@dataclass(frozen=True)
class HEALPix:
    """Wrap apply(params, faces) with fixed bilinear interpolation in both directions.

    Faces have axes (face, y, x, channel) in healpy's local face coordinates.
    Use for intensive fields such as temperature, not conserved mass.
    """

    nside: int

    def __call__(self, grid, apply):
        hp = import_module("healpy")

        n = self.nside
        if type(n) is not int or not hp.isnsideok(n, nest=True):
            raise ValueError("nside must be a positive HEALPix power of two")
        face, y, x = np.indices((12, n, n))
        pixels = hp.xyf2pix(n, x, y, face, nest=True)
        theta, phi = hp.pix2ang(n, pixels, nest=True)
        lon, lat = np.asarray(grid.longitudes), np.asarray(grid.latitudes)
        # Longitude wraps at the seam. Extend the nearest Gaussian row at each pole.
        u = np.mod(phi - lon[0], 2 * np.pi) * len(lon) / (2 * np.pi)
        v = np.interp(np.pi / 2 - theta, lat, np.arange(len(lat)))
        i, j = np.floor(u).astype(int), np.floor(v).astype(int)
        dx, dy = u - i, v - j
        west, east = i % len(lon), (i + 1) % len(lon)
        north = np.minimum(j + 1, len(lat) - 1)
        indices = np.stack(
            [west * len(lat) + j, east * len(lat) + j, west * len(lat) + north, east * len(lat) + north]
        )
        weights = np.stack([(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy])
        neighbors, factors = hp.get_interp_weights(n, np.pi / 2 - lat[None, :], lon[:, None], nest=True)
        inverse = np.argsort(pixels.ravel())[neighbors]

        def interpolate(values, indices, weights):
            flat = values.reshape(-1, values.shape[-1])
            return jnp.sum(flat[indices] * jnp.asarray(weights)[..., None], axis=0)

        def on_grid(params, features):
            faces = interpolate(features, indices, weights)
            result = apply(params, faces)
            if result.shape != (12, n, n, 1):
                raise ValueError("HEALPix heating must have shape (12, nside, nside, 1)")
            return interpolate(result, inverse, factors)

        return on_grid
