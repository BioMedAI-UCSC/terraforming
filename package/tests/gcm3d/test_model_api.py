"""Public Mars preset, external forecasts and gradient checks."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("dinosaur")
from src.framework.gcm._dinosaur import jax, jnp
from src.celestials.planets.mars import MarsGCM
from terraforming import interventions

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def model():
    return MarsGCM()


def test_mars_defaults_and_cold_start(model):
    assert model.config.steps_per_sol == 384
    assert model.config.radiation_update_seconds == 8 * model.config.dt_seconds
    assert model.config.reference_pressure_pa == 705.0
    state = model.initialize()
    assert model.features(state).shape == (64, 32, 56 + 9)
    assert state.surface_temperature.shape == (1, 64, 32)
    assert np.isfinite(state.surface_temperature).all()
    np.testing.assert_allclose(model.area_weights.sum(), 1.0)
    np.testing.assert_array_equal(state.dynamics.tracers["dust_mass"], 0.0)


@pytest.mark.parametrize(
    "setting",
    [
        {"surface_pressure_pa": 0.0},
        {"initial_temperature_k": -1.0},
        {"solar_luminosity": np.nan},
        {"eccentricity": 1.0},
        {"obliquity_deg": 181.0},
        {"dust_scale": -0.1},
    ],
)
def test_invalid_climate_is_rejected_before_loading_inputs(setting, tmp_path):
    with pytest.raises(ValueError, match=next(iter(setting))):
        MarsGCM(data_dir=tmp_path, **setting)


def test_custom_climate_sets_pressure_orbit_and_dust(model):
    climate = MarsGCM(
        resolution="T10-32x32",
        layers=15,
        sigma_interfaces=np.linspace(0, 1, 16),
        surface_pressure_pa=100_000.0,
        initial_temperature_k=220.0,
        solar_luminosity=0.75,
        eccentricity=0.0,
        obliquity_deg=33.5,
        dust_scale=0.0,
    )
    state = climate.initialize()
    fields = climate.fields(state)
    assert fields["air_temperature_k"].shape == (15, 32, 32)
    np.testing.assert_allclose(fields["air_temperature_k"], 220.0)
    np.testing.assert_allclose(fields["surface_temperature_k"], 220.0)
    pressure = fields["surface_pressure_pa"]
    assert np.ptp(pressure) > 0.0
    np.testing.assert_allclose((pressure * climate.area_weights).sum(), 100_000, rtol=1e-10)
    assert climate.config.reference_pressure_pa == 100_000.0
    assert climate.forcing.eccentricity == 0.0
    assert climate.forcing.axial_tilt_rad == pytest.approx(np.deg2rad(33.5))
    assert climate.forcing.tsi_1au_w_m2 == pytest.approx(0.75 * model.forcing.tsi_1au_w_m2)
    assert climate.config.steps_per_sol == 384
    np.testing.assert_array_equal(state.auxiliary_fields["dust_surface_kg_m2"], 0.0)
    assert climate._options.get("dust_background_options") is None
    assert model.config.reference_pressure_pa == 705.0


def test_mars_owns_simulation_and_exposes_physical_fields(model):
    assert MarsGCM.__module__.startswith("src.celestials.planets.mars.")
    assert interventions.InterventionController.__module__ == "src.interventions.controller"
    state = model.initialize()
    fields = model.fields(state)
    for wind in ("eastward_wind_ms", "northward_wind_ms"):
        assert fields[wind].shape == (56, 64, 32)
        np.testing.assert_allclose(fields[wind], 0.0, atol=1e-12)
    np.testing.assert_allclose(fields["air_temperature_k"], 170.0, atol=1e-10)
    np.testing.assert_allclose(fields["surface_temperature_k"], state.surface_temperature[0])
    np.testing.assert_allclose(fields["insolation_w_m2"], model.features(state)[..., -1])
    assert fields["elevation_m"].shape == (64, 32)


def test_external_forecast_receives_the_advanced_state_once(model, monkeypatch):
    initial = model.initialize()
    calls = []

    def predict(fields):
        calls.append(fields["surface_temperature_k"])
        return fields["surface_temperature_k"] + 1.0

    def advance(state):
        return state._replace(surface_temperature=state.surface_temperature + 2.0)

    monkeypatch.setattr(model, "_step", advance)
    result = model.run(initial, steps=3, output=predict)
    assert len(calls) == 1
    np.testing.assert_allclose(result, initial.surface_temperature[0] + 7.0)


def test_duration_dust_and_params_validation(model):
    for kwargs in ({}, {"steps": 1, "sols": 1}, {"steps": True}, {"sols": -1}):
        with pytest.raises(ValueError, match="steps|integer"):
            model.run(**kwargs)
    with pytest.raises(ValueError, match="params"):
        model.run(steps=1, params={})
    with pytest.raises(ValueError, match="dust_scale"):
        model.run(steps=1, dust_scale=-1.0)
    with pytest.raises(ValueError, match="longitude_batch_size"):
        MarsGCM(longitude_batch_size=3)


def test_one_time_dust_scaling_and_sol_conversion(model, monkeypatch):
    state = model.initialize()
    tracers = dict(state.dynamics.tracers)
    for name in ("dust_mass", "dust_number"):
        tracers[name] = jnp.ones_like(tracers[name])
    state = state._replace(dynamics=replace(state.dynamics, tracers=tracers))

    def advance(s):
        return s._replace(dynamics=replace(s.dynamics, sim_time=s.dynamics.sim_time + 1.0))

    monkeypatch.setattr(model, "_step", advance)
    result = model.run(state, sols=1, dust_scale=1.3)
    assert result.dynamics.sim_time == 384
    for name in ("dust_mass", "dust_number"):
        np.testing.assert_allclose(result.dynamics.tracers[name], 1.3)
        np.testing.assert_array_equal(state.dynamics.tracers[name], 1.0)


@pytest.mark.slow
def test_heating_parameter_reaches_ames_forecast():
    def heating(gain, features):
        return gain * features[..., :1] / 200.0

    model = MarsGCM(layers=24, neural_component=heating)
    state = model.initialize()
    with pytest.raises(ValueError, match="params"):
        model.run(state, steps=1)

    def objective(gain):
        forecast = model.run(state, steps=1, params=gain)
        return forecast.dynamics.temperature_variation.mean()

    value, derivative = jax.jit(jax.value_and_grad(objective))(0.0)
    assert np.isfinite(value) and np.isfinite(derivative) and derivative > 0.0
    forecast = jax.jit(objective)
    difference = (forecast(1.0e-3) - forecast(-1.0e-3)) / 2.0e-3
    np.testing.assert_allclose(derivative, difference, rtol=1.0e-3)
