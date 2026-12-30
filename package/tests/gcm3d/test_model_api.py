"""Public Mars preset, neural grid adapter and gradient checks."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("dinosaur")
from src.framework.gcm._dinosaur import jax, jnp
from src.framework.gcm.coordinates import grid
from terraforming import HEALPix, MarsGCM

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


def test_healpix_constant_and_gradient():
    pytest.importorskip("healpy")

    def apply(gain, faces):
        assert faces.shape == (12, 8, 8, 2)
        return gain * faces[..., :1]

    component = HEALPix(8)(grid("T21"), apply)
    features = jnp.ones((64, 32, 2))
    np.testing.assert_allclose(component(2.0, features), 2.0, atol=1e-12)
    grad = jax.grad(lambda gain: component(gain, features).mean())(2.0)
    np.testing.assert_allclose(grad, 1.0, atol=1e-12)
    with pytest.raises(ValueError, match="shape"):
        HEALPix(8)(grid("T21"), lambda p, x: x)(None, features)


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
