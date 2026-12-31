"""Mars model, constants, and planet-specific GCM components."""

from src.celestials.planets.mars.planet import *  # noqa: F401,F403


def __getattr__(name):
    """Load the optional JAX stack only when a caller requests the 3-D model."""
    if name == "MarsGCM":
        from .gcm import MarsGCM

        return MarsGCM
    raise AttributeError(name)
