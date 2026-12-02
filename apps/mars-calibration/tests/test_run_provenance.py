import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mars_calibration.provenance import hardware,snapshot_sources,source_hashes,validate_resume_identity


def test_unavailable_cpu_is_not_mislabeled_as_architecture(monkeypatch):
    import mars_calibration.provenance as p
    monkeypatch.setattr(p.platform,'processor',lambda:'arm')
    monkeypatch.setattr(p.platform,'system',lambda:'Other')
    result=hardware([SimpleNamespace(platform='gpu',device_kind='Named GPU')])
    assert result['cpu_model'] is None
    assert result['cpu_model_status']=='unavailable'
    assert result['devices'][0]['kind']=='Named GPU'


def test_snapshot_preserves_uncommitted_source_without_copying_other_files(tmp_path):
    root=tmp_path/'repo';(root/'scripts').mkdir(parents=True)
    source=root/'scripts/run.py';source.write_bytes(b'print("uncommitted")\r\n')
    (root/'scripts/private.env').write_text('not source')
    out=tmp_path/'run'
    records=snapshot_sources(root,out)
    assert len(records)==1
    assert records[0]['sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
    assert (out/records[0]['snapshot']).read_bytes()==source.read_bytes()
    source.write_text('changed')
    assert (out/records[0]['snapshot']).read_bytes()!=source.read_bytes()


def test_snapshot_includes_packaged_physics_table(tmp_path):
    root=tmp_path/'repo'
    table=root/'package/src/framework/physics/co2_12band_tables.npz'
    table.parent.mkdir(parents=True)
    table.write_bytes(b'numerical table')
    records=snapshot_sources(root,tmp_path/'run')
    assert [r['path'] for r in records]==[str(table.relative_to(root))]
    assert (tmp_path/'run'/records[0]['snapshot']).read_bytes()==table.read_bytes()


def test_table_only_change_rejects_resume_before_snapshot_overwrite(tmp_path):
    root=tmp_path/'repo'
    table=root/'package/src/framework/physics/co2_12band_tables.npz'
    table.parent.mkdir(parents=True)
    table.write_bytes(b'original table')
    out=tmp_path/'run'
    snapshot=snapshot_sources(root,out)[0]
    path=out/'configuration.json'
    path.write_text(json.dumps(dict(identity=dict(source_sha256=source_hashes(root)))))
    validate_resume_identity(path,dict(source_sha256=source_hashes(root)))
    table.write_bytes(b'changed table')
    with pytest.raises(ValueError,match='source, inputs or numerical configuration changed'):
        validate_resume_identity(path,dict(source_sha256=source_hashes(root)))
    assert (out/snapshot['snapshot']).read_bytes()==b'original table'
