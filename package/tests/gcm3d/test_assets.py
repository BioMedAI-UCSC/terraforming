"""Asset failures name the file and recovery action without unsafe fallbacks."""
from zipfile import BadZipFile, ZipFile

import numpy as np
import pytest

from src.framework.physics.assets import load_npz


def test_loaded_arrays_remain_usable_after_archive_closes(tmp_path):
    path=tmp_path/'table.npz'
    np.savez(path,values=np.array([1.,2.]),source=np.array('reference'))
    data=load_npz(path)
    path.unlink()
    np.testing.assert_array_equal(data['values'],[1.,2.])
    assert data['source'].item()=='reference'


def test_missing_asset_names_path_and_recovery(tmp_path):
    path=tmp_path/'missing.npz'
    with pytest.raises(FileNotFoundError) as caught:
        load_npz(path)
    assert str(path) in str(caught.value)
    assert 'reinstall' in str(caught.value)
    assert isinstance(caught.value.__cause__,FileNotFoundError)


def test_unreadable_asset_keeps_permission_error(tmp_path,monkeypatch):
    path=tmp_path/'private.npz'
    def denied(*args,**kwargs): raise PermissionError(13,'Permission denied')
    monkeypatch.setattr(np,'load',denied)
    with pytest.raises(PermissionError) as caught:
        load_npz(path)
    assert str(path) in str(caught.value)
    assert 'permissions' in str(caught.value)


@pytest.mark.parametrize('kind',['empty','text','truncated-zip','bad-member','object-array','npy'])
def test_invalid_archive_names_path_and_preserves_cause(tmp_path,kind):
    path=tmp_path/'broken.npz'
    if kind=='empty': path.touch()
    elif kind=='text': path.write_bytes(b'not an archive')
    elif kind=='truncated-zip': path.write_bytes(b'PK\x03\x04bad')
    elif kind=='bad-member':
        with ZipFile(path,'w') as archive: archive.writestr('values.npy',b'\x93NUMPYbad')
    elif kind=='object-array': np.savez(path,values=np.array([{}],dtype=object))
    else:
        with path.open('wb') as stream: np.save(stream,np.array([1.]))
    with pytest.raises(ValueError) as caught:
        load_npz(path)
    assert str(path) in str(caught.value)
    assert 'restore' in str(caught.value)
    assert isinstance(caught.value.__cause__,(ValueError,EOFError,BadZipFile))
