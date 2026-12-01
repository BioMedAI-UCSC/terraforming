import json
import numpy as np
import pytest
from cli.models import AerosolConfig, PlanetConfig


def _build_legacy_archive(src, dst, requested_ls, paired, identity_fn):
    with np.load(src, allow_pickle=False) as data:
        arrays = {k: np.array(data[k]) for k in data.files if k != 'metadata'}
        metadata = json.loads(str(data['metadata']))
    config = metadata['configuration']
    cases = config['cases'].values() if paired else [config]
    legacy_angle = float(np.radians(requested_ls))
    for case in cases:
        case['schema'] = 2
        case['forcing']['init_orbital_angle_rad'] = legacy_angle
        case['start_contract']['forcing']['init_orbital_angle_rad'] = legacy_angle
    metadata['identity'] = identity_fn(config)
    arrays['metadata'] = np.asarray(json.dumps(metadata))
    np.savez(dst, **arrays)
    return metadata


@pytest.mark.parametrize('paired', [False, True])
def test_legacy_schema2_checkpoint_resume(tmp_path, paired):
    pytest.importorskip('dinosaur')
    from cli.aerosols import run
    from src.interventions.aerosols import checkpoint

    ls = 150.0
    config = AerosolConfig(duration_s=5, dt_s=5, n_layers=4, paired=paired)
    planet = PlanetConfig()
    run(config, planet, tmp_path / 'fresh', initial_ls_deg=ls, should_stop=lambda: True)
    fresh_ckpt = tmp_path / 'fresh' / 'restart.npz'
    fresh_cfg = checkpoint.read_configuration(fresh_ckpt)
    legacy_ckpt = tmp_path / 'legacy.npz'
    legacy_meta = _build_legacy_archive(fresh_ckpt, legacy_ckpt, ls, paired, checkpoint.identity)

    legacy_angle = float(np.radians(ls))
    for case in (fresh_cfg['cases'].values() if paired else [fresh_cfg]):
        assert case['schema'] == 3
        fresh_angle = case['forcing']['init_orbital_angle_rad']
        assert fresh_angle != pytest.approx(legacy_angle)
        assert case['start_contract']['forcing']['init_orbital_angle_rad'] == fresh_angle

    for ckpt in (fresh_ckpt, legacy_ckpt):
        for kwargs in ({'initial_ls_deg': 30.0}, {'initial_ls_deg': ls, 'co2_lw_scale': 1.5}):
            with pytest.raises(ValueError, match='configuration/assets'):
                run(config, planet, tmp_path / 'bad', resume=ckpt, should_stop=lambda: True, **kwargs)

    run(config, planet, tmp_path / 'resumed', resume=legacy_ckpt, initial_ls_deg=ls, should_stop=lambda: True)
    resumed_cfg = checkpoint.read_configuration(tmp_path / 'resumed' / 'restart.npz')
    assert resumed_cfg == legacy_meta['configuration']
    assert checkpoint.identity(resumed_cfg) == legacy_meta['identity']
