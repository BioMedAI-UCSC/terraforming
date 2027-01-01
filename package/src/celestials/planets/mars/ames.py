"""Shared Ames setup for the Mars model and the reference comparison driver."""

import dataclasses
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from src.framework.gcm._dinosaur import jnp, scales
from src.celestials.planets.mars.maps import initial_rest_state


def reference_configuration(
    grid,
    data_directory,
    dt_seconds,
    *,
    moment_water=True,
    dust_opacity_from_aerosol=False,
    scale_surface_flux=False,
    solar_constant_w_m2=None,
    linear_k_interpolation=False,
    shortwave_ramp_sols=-1.0,
    fixed_calendar_date=-1,
    surface_map_options=None,
    longitude_batch_size=None,
    dust_scale=1.0,
):
    """Released present-Mars cloud switches from build_run/fms_mars_clouds_v3.2."""
    from src.celestials.planets.mars.reference_constants import AMES_BODY_3D, reference_radiative_forcing
    from src.celestials.planets.mars.surface import reference_surface_fields_on_grid
    from src.celestials.planets.mars.boundary_inputs import polar_water_on_grid
    from src.celestials.planets.mars.dust_scenario import (
        load_scenario_on_grid,
        load_injection_fractions_on_grid,
        load_local_time_fractions_on_grid,
    )
    from src.framework.physics.soil_frost import subsurface_properties
    from src.framework.physics.particle_optics import make_particle_provider
    from src.framework.physics.radiative_transfer import make_radiation_component
    from src.framework.physics.water_bulk import WATER_CLOUD_TRACER

    data_directory = Path(data_directory)
    fields = reference_surface_fields_on_grid(grid, data_directory, **(surface_map_options or {}))
    diffusivity, capacity = subsurface_properties(
        jnp.asarray(grid.latitudes)[None, :], fields["thermal_inertia"], fields["grs_ice_latitude_deg"]
    )
    if dust_scale == 0 and dust_opacity_from_aerosol:
        raise ValueError("Prescribed dust opacity requires a nonzero dust_scale")
    forcing = dataclasses.replace(
        reference_radiative_forcing(solar_constant_w_m2=solar_constant_w_m2),
        albedo=jnp.asarray(fields["albedo"]),
        emissivity=jnp.asarray(fields["emissivity"]),
        co2_frost_radiative_properties=True,
        water_frost_radiative_properties=True,
        diurnal=True,
    )
    radiation_interval = 1848.0
    radiation = make_radiation_component(
        make_particle_provider(
            bands=12,
            dust_tracers=(("dust_mass", "dust_number"),) if dust_scale else (),
            water_moment_tracers=(WATER_CLOUD_TRACER, "water_core_mass", "water_ice_number")
            if moment_water
            else None,
        ),
        radiation_interval_seconds=radiation_interval,
        radiation_mode="12band",
        scale_surface_flux=scale_surface_flux,
        linear_k_interpolation=linear_k_interpolation,
        shortwave_ramp_sols=shortwave_ramp_sols,
        fixed_calendar_date=fixed_calendar_date,
        longitude_batch_size=longitude_batch_size,
    )
    options: dict[str, Any] = dict(
        soil_diffusivity=diffusivity,
        soil_volumetric_heat_capacity=capacity,
        reference_pressure_pa=705.0,
        radiation_update_seconds=radiation_interval,
        moment_water=moment_water,
        moment_dust=not moment_water,
        dust_opacity_channel=1,
        dust_optical_bands=12,
        initial_water_surface_kg_m2=polar_water_on_grid(grid, data_directory),
        initial_water_vapor_ratio=0.0,
        initial_dust_mass_ratio=0.0,
        initial_dust_number_per_kg=0.0,
        rayleigh_options=dict(model_top=True),
        moment_cloud_options=dict(microtimestep=30.0, contact=0.95, latent_heat=False)
        if moment_water
        else None,
    )
    if dust_scale:
        scenario = load_scenario_on_grid(
            grid, data_directory / "DustScenario_MY30.nc", map_scale=3.67 * dust_scale
        )
        options["dust_background_options"] = dict(scenario=scenario, effective_radius_m=2e-6)
    else:
        options["initial_dust_surface_kg_m2"] = 0.0
    if dust_opacity_from_aerosol:
        from src.framework.physics.prescribed_dust import make_fixed_dust_provider

        forcing = dataclasses.replace(forcing, dust_visible_optical_depth=0.0)
        options["dust_opacity_from_aerosol"] = True
        scenario = options["dust_background_options"].pop("scenario")
        options["dust_background_options"]["fixed_dust_provider"] = make_fixed_dust_provider(
            bands=12, scenario=scenario, fixed_calendar_date=fixed_calendar_date
        )
    fraction_path = data_directory / "radius_scenario.nc"
    if dust_scale and fraction_path.is_file():
        options["dust_background_options"]["injection_fraction_scenario"] = (
            load_injection_fractions_on_grid(grid, fraction_path, 1)
        )
    local_time_path = data_directory / "localtime_frac.nc"
    if dust_scale and local_time_path.is_file():
        options["dust_background_options"]["local_time_scenario"] = load_local_time_fractions_on_grid(
            grid, local_time_path
        )
    inputs = (
        "mars_thermal_inertia8_2011.nc",
        "mars_TES_albedo8_new.nc",
        "mars_sfc_emissivity8.nc",
        "GRS_interp16.nc",
        "npcflag8.nc",
        "DustScenario_MY30.nc",
    )
    for optional in (fraction_path, local_time_path):
        if optional.is_file():
            inputs += (optional.name,)
    hashes = {name: hashlib.sha256((data_directory / name).read_bytes()).hexdigest() for name in inputs}
    return AMES_BODY_3D, forcing, radiation, options, hashes


def reference_divergence_diffusivity(truncation, layers):
    """Recorded native background D2 divided by its advective substep."""
    presets = {"T21": ("C24", 0.26624905e11, 9.625, 24), "T42": ("C48", 0.65910968e10, 4.8125, 48)}
    if truncation not in presets or layers < 2:
        raise ValueError("native top divergence damping requires T21 or T42 and at least two layers")
    native, area, substep_seconds, substeps = presets[truncation]
    profile = [0.2 * area / substep_seconds, 0.04 * area / substep_seconds] + [0.0] * (layers - 2)
    metadata = dict(
        native_grid=native,
        minimum_corner_area_m2=area,
        area_printed_significant_digits=8,
        native_physics_step_seconds=231.0,
        native_advective_substeps=substeps,
        native_advective_substep_seconds=substep_seconds,
        background_d2_coefficients=[0.2, 0.04],
        diffusivity_m2_s=profile,
        operator="spectral-exponential-divergence-after-dynamics",
        source_commit="29654ea167575fa73b65f7f2ceb85f1682884ddd",
        native_metadata_sha256="fca173f9388d6bc69cff30d1d41884b726412fe2e4aa6e6dc615630aa8cbc79b",
    )
    return profile, metadata


def reference_rest_state(
    coords,
    specs,
    body,
    elevation_nodal_m,
    *,
    temperature_k=170.0,
    isothermal=True,
    pressure_scheme="native",
):
    """Released hydro_eq pressure, or explicit isothermal sigma balance at its mass."""
    if pressure_scheme not in ("native", "sigma-balanced"):
        raise ValueError("initial pressure scheme must be native or sigma-balanced")
    if pressure_scheme == "sigma-balanced" and not isothermal:
        raise ValueError("sigma-balanced pressure requires an isothermal atmosphere")
    from src.framework.physics.hydrostatic_initialization import surface_pressure, air_temperature
    from src.framework.physics.vertical_grid import coefficients
    from src.framework.gcm.dynamics import reference_temperature

    grid = coords.horizontal
    dynamics = initial_rest_state(
        coords, specs, body, np.zeros(grid.nodal_shape), t_ref_k=170.0, p0_pa=705.0
    )
    scale = float(specs.dimensionalize(1.0, scales.units.pascal).magnitude)
    top = coefficients(56, 705.0)[0][0]
    pressure = surface_pressure(
        body.gravity_m_s2 * jnp.asarray(elevation_nodal_m),
        grid.quadrature_weights,
        temperature_k=temperature_k,
        gas_constant=body.gas_constant_j_kg_k,
        top_pressure_pa=top,
    )
    log_pressure = grid.to_modal(jnp.log(pressure[None] / scale))
    resolved = jnp.exp(grid.to_nodal(log_pressure))[0] * scale
    if pressure_scheme == "sigma-balanced":
        # Match the core terrain cutoff, then preserve the native projected gas mass.
        weights = jnp.broadcast_to(jnp.asarray(grid.quadrature_weights), resolved.shape)
        target = jnp.sum(resolved * weights) / jnp.sum(weights)
        log_pressure = grid.clip_wavenumbers(
            grid.to_modal(
                (
                    -body.gravity_m_s2
                    * jnp.asarray(elevation_nodal_m)
                    / (body.gas_constant_j_kg_k * temperature_k)
                )[None]
            )
        )
        unscaled = jnp.exp(grid.to_nodal(log_pressure))[0]
        offset = jnp.log(target / (scale * jnp.sum(unscaled * weights) / jnp.sum(weights)))
        log_pressure = log_pressure + grid.to_modal(jnp.broadcast_to(offset, coords.surface_nodal_shape))
        resolved = jnp.exp(grid.to_nodal(log_pressure))[0] * scale
    half = jnp.asarray(coords.vertical.boundaries)[:, None, None] * resolved
    temperature = air_temperature(
        half,
        resolved,
        temperature_k=temperature_k,
        isothermal=isothermal,
        gravity=body.gravity_m_s2,
        cp=body.cp_j_kg_k,
    )
    kelvin = float(specs.nondimensionalize(1.0 * scales.units.kelvin))
    reference = jnp.asarray(reference_temperature(coords, body))[:, None, None]
    variation = grid.to_modal(temperature * kelvin - reference)
    return dataclasses.replace(
        dynamics, log_surface_pressure=log_pressure, temperature_variation=variation
    )


def reference_surface_temperature_k(latitude_rad, *, equilibrated=True, soil_temperature_k=170.0):
    """Released equilibrated-latitude or uniform soil cold start."""
    latitude = jnp.asarray(latitude_rad)
    if not equilibrated:
        return jnp.full_like(latitude, soil_temperature_k)
    return jnp.where(
        latitude < -15.0 * jnp.pi / 180.0,
        165.0 + 55.5 * 0.5 * (1.0 + jnp.cos((latitude + 0.261799) * 180.0 / 75.0)),
        167.0 + 52.0 * jnp.cos((latitude + 0.261799) * 90.0 / 105.0),
    )
