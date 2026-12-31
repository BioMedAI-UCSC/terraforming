"""Mars-specific configuration for the reusable framework GCM physics."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import file_digest
from pathlib import Path

import numpy as np

from src.celestials.planets.mars import planet as mars
from src.celestials.planets.mars.ames import (
    reference_configuration,
    reference_divergence_diffusivity,
    reference_rest_state,
    reference_surface_temperature_k,
)
from src.celestials.planets.mars.reference_constants import AMES_BODY_3D
from src.celestials.planets.mars.topography import mola_modal_orography, regrid_to_nodal
from src.framework.gcm import physics_specs, rollout
from src.framework.gcm._dinosaur import jax, jnp, scales
from src.framework.gcm.coordinates import coordinate_system
from src.framework.physics.dinosaur_physics import build_step, initial_state
from src.framework.physics.gcm import (
    CO2Forcing,
    RadiativeForcing,
    mean_anomaly_for_ls,
    state_fields,
)
from src.framework.physics.vertical_grid import sigma_boundaries


def radiative_forcing(
    albedo: float = 0.25,
    greenhouse_factor: float = 1.02,
    diurnal: bool = True,
    init_orbital_angle_rad: float = 0.0,
    co2_radiation_enabled: bool = False,
    dust_visible_optical_depth: object = 0.0,
    dust_longwave_optical_depth: object = 0.0,
) -> RadiativeForcing:
    """Build GCM radiative forcing from the canonical Mars constants."""
    return RadiativeForcing(
        albedo=albedo,
        greenhouse_factor=greenhouse_factor,
        emissivity=float(mars.MARS_SURFACE_EMISSIVITY),
        stefan_boltzmann=float(mars.STEFAN_BOLTZMANN),
        thermal_inertia=float(mars.MARS_THERMAL_INERTIA),
        rotation_period_s=float(mars.MARS_ROTATION_PERIOD),
        axial_tilt_rad=float(mars.MARS_AXIAL_TILT),
        ls_perihelion_rad=float(mars.MARS_LS_PERIHELION),
        orbital_period_s=float(mars.MARS_ORBITAL_PERIOD),
        semi_major_axis_m=float(mars.MARS_SEMI_MAJOR_AXIS),
        eccentricity=float(mars.MARS_ECCENTRICITY),
        init_orbital_angle_rad=init_orbital_angle_rad,
        diurnal=diurnal,
        co2_radiation_enabled=co2_radiation_enabled,
        dust_visible_optical_depth=dust_visible_optical_depth,
        dust_longwave_optical_depth=dust_longwave_optical_depth,
        co2_frost_radiative_properties=True,
    )


def co2_forcing(
    exchange_rate_pa_s_per_k: float = 1.0e-4,
    escape_rate_kg_s: float = 0.0,
    energy_limited: bool = True,
) -> CO2Forcing:
    """Build CO2-cycle forcing from the canonical Mars constants."""
    return CO2Forcing(
        frost_point_k=float(mars.MARS_CO2_FROST_POINT),
        latent_heat_j_kg=float(mars.MARS_CO2_LATENT_HEAT),
        gravity_m_s2=float(mars.MARS_BODY_3D.gravity_m_s2),
        thermal_inertia=float(mars.MARS_THERMAL_INERTIA),
        exchange_rate_pa_s_per_k=exchange_rate_pa_s_per_k,
        escape_rate_kg_s=escape_rate_kg_s,
        energy_limited=energy_limited,
    )


@dataclass(frozen=True)
class MarsConfig:
    resolution: str
    layers: int
    dust_scale: float
    data_dir: Path
    longitude_batch_size: int | None
    radiation_update_seconds: float
    reference_pressure_pa: float
    dust_optical_bands: int
    moment_water: bool
    moment_dust: bool
    dt_seconds: int = 231
    hyperdiffusion_sols: float = 0.1
    initial_ls_deg: float = 0.0

    @property
    def steps_per_sol(self):
        return round(AMES_BODY_3D.solar_day_seconds / self.dt_seconds)


def _check_inputs(directory, hashes):
    terrain = directory / "mars_topo_mola16.nc"
    with terrain.open("rb") as stream:
        hashes[terrain.name] = file_digest(stream, "sha256").hexdigest()
    lines = (directory / "SHA256SUMS").read_text().splitlines()
    expected = {name: digest for digest, name in (line.split() for line in lines)}
    if len(lines) != 7 or hashes.keys() != expected.keys():
        raise ValueError("Expected exactly the seven Ames inputs listed in SHA256SUMS")
    for name, digest in hashes.items():
        if digest != expected[name]:
            raise ValueError(f"Ames checksum mismatch for {name}")
    return terrain


def _scale_dust(state, multiplier):
    from jax.core import Tracer

    if jnp.ndim(multiplier) != 0:
        raise ValueError("dust_scale must be a scalar")
    if isinstance(multiplier, Tracer):
        multiplier = jnp.where(jnp.isfinite(multiplier) & (multiplier >= 0), multiplier, jnp.nan)
    elif not np.isfinite(multiplier) or multiplier < 0:
        raise ValueError("dust_scale must be finite and nonnegative")
    tracers = dict(state.dynamics.tracers)
    for name in ("dust_mass", "dust_number"):
        tracers[name] = tracers[name] * multiplier
    return state._replace(dynamics=replace(state.dynamics, tracers=tracers))


class MarsGCM:
    """Present-day Mars. Construct once, then use run inside JAX transformations.

    The constructor's dust_scale multiplies the seasonal MY30 background.
    A run's dust_scale instead perturbs suspended dust once at the initial time.
    The optional neural_component(params, features) returns one heating score
    per horizontal cell. NeuralTendency bounds it before adding it to dynamics.
    """

    @jax.enable_x64()
    def __init__(
        self,
        *,
        resolution="T21",
        layers=56,
        dust_scale=1.0,
        data_dir=None,
        longitude_batch_size=2,
        neural_component=None,
    ):
        if neural_component is not None and not callable(neural_component):
            raise TypeError("neural_component must be callable")
        directory = (
            Path(data_dir) if data_dir is not None else Path(__file__).with_name("ames_inputs")
        )
        self.coords = coordinate_system(
            resolution, layers, sigma_boundaries=sigma_boundaries(layers)
        )
        damping, _ = reference_divergence_diffusivity(resolution, layers)
        self.grid = self.coords.horizontal
        if longitude_batch_size is not None and (
            type(longitude_batch_size) is not int
            or longitude_batch_size < 1
            or self.grid.nodal_shape[0] % longitude_batch_size
        ):
            raise ValueError(
                "longitude_batch_size must be a positive divisor of the longitude count"
            )
        self.body, base, radiation, options, hashes = reference_configuration(
            self.grid,
            directory,
            MarsConfig.dt_seconds,
            longitude_batch_size=longitude_batch_size,
            dust_scale=dust_scale,
        )
        terrain = _check_inputs(directory, hashes)
        self.config = MarsConfig(
            resolution,
            layers,
            dust_scale,
            directory.resolve(),
            longitude_batch_size,
            radiation_update_seconds=options["radiation_update_seconds"],
            reference_pressure_pa=options["reference_pressure_pa"],
            dust_optical_bands=options["dust_optical_bands"],
            moment_water=options["moment_water"],
            moment_dust=options["moment_dust"],
        )
        self.specs = physics_specs(self.body)
        self.forcing = replace(
            base, init_orbital_angle_rad=mean_anomaly_for_ls(self.config.initial_ls_deg, base)
        )
        self.elevation_m = regrid_to_nodal(self.coords, mola_path=terrain)
        self._initial = {k: options.pop(k) for k in list(options) if k.startswith("initial_")}
        self._options = dict(
            options,
            radiation_component=radiation,
            orography=mola_modal_orography(
                self.coords, self.specs, elevation_nodal_m=self.elevation_m
            ),
            divergence_diffusivity_m2_s=damping,
            hyperdiffusion_tau_seconds=self.config.hyperdiffusion_sols
            * self.body.solar_day_seconds,
        )
        weights = jnp.broadcast_to(jnp.asarray(self.grid.quadrature_weights), self.grid.nodal_shape)
        self.area_weights = weights / weights.sum()
        self._apply = neural_component
        self._step = self._build_step(None) if self._apply is None else None

    @jax.enable_x64()
    def initialize(self):
        """Start from hydrostatic rest with polar ice and latitude-dependent soil temperature."""
        dynamics = reference_rest_state(self.coords, self.specs, self.body, self.elevation_m)
        state = initial_state(
            replace(dynamics, sim_time=0.0),
            self.coords,
            self.specs,
            moment_water=self.config.moment_water,
            radiation_update_seconds=self.config.radiation_update_seconds,
            **self._initial,
        )
        soil = reference_surface_temperature_k(self.grid.latitudes)
        soil = soil * float(self.specs.nondimensionalize(1.0 * scales.units.kelvin))
        return state._replace(
            surface_temperature=jnp.broadcast_to(soil, state.surface_temperature.shape),
            ground_temperature=jnp.broadcast_to(soil, state.ground_temperature.shape),
        )

    def _build_step(self, tendency):
        return build_step(
            self.coords,
            self.specs,
            self.body,
            self.forcing,
            self.config.dt_seconds,
            neural_tendency=tendency,
            **self._options,
        )

    @jax.enable_x64()
    def features(self, state):
        """Return physical inputs in (longitude, latitude, channel) order."""
        from src.framework.neural import state_features

        return state_features(state, self.coords, self.specs, self.body, self.forcing)

    @jax.enable_x64()
    def fields(self, state):
        """Expose named physical fields with axes (level, longitude, latitude) or (longitude, latitude)."""
        return dict(
            state_fields(state, self.coords, self.specs, self.body, self.forcing),
            elevation_m=jnp.asarray(self.elevation_m),
        )

    def _advance(self, params, state):
        if self._step is not None:
            return self._step(state)
        from src.framework.neural import NeuralTendency

        tendency = NeuralTendency(self.config.layers).bind(
            params,
            coords=self.coords,
            specs=self.specs,
            body=self.body,
            forcing=self.forcing,
            apply=self._apply,
        )
        return self._build_step(tendency)(state)

    @jax.enable_x64()
    def run(self, state=None, *, steps=None, sols=None, dust_scale=None, params=None, output=None):
        """Advance the GCM and optionally pass the final fields to an external callable.

        The output callable runs once outside the solver. It can use a separate
        runtime such as PyTorch. Without it, return the restartable model state.
        """
        if output is not None and not callable(output):
            raise TypeError("output must be callable")
        if (steps is None) == (sols is None):
            raise ValueError("Specify exactly one of steps or sols")
        count = steps if steps is not None else sols
        if type(count) is not int or count < 1:
            raise ValueError("Duration must be a positive integer")
        if sols is not None:
            count *= self.config.steps_per_sol
        if (self._apply is None) != (params is None):
            raise ValueError("Supply params exactly when using a neural_component")
        if state is None:
            state = self.initialize()
        if dust_scale is not None:
            state = _scale_dust(state, dust_scale)
        final = rollout(self._advance, params, state, count, remat=True).final_state
        return final if output is None else output(self.fields(final))


__all__ = ["MarsGCM", "co2_forcing", "radiative_forcing"]
