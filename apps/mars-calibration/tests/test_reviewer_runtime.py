"""Exercise preparation guards and the actual process scheduler without a GPU."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

SCRIPT=Path(__file__).resolve().parents[3]/'scripts/reviewer_runtime.py'


def runtime():
    spec=importlib.util.spec_from_file_location('reviewer_runtime',SCRIPT)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gpu_refuses_missing_preparation_without_installing(tmp_path,monkeypatch):
    m=runtime()
    monkeypatch.setenv('EXPERIMENT_GPU','1')
    monkeypatch.setattr(m.subprocess,'run',lambda *a,**k:pytest.fail('GPU tried to install dependencies'))
    with pytest.raises(RuntimeError,match='CPU'):
        m.prepared_runtime(tmp_path,tmp_path/'work',[],prepare_only=False)


def test_gpu_rejects_prepare_only_before_installing(tmp_path,monkeypatch):
    m=runtime()
    monkeypatch.setenv('EXPERIMENT_GPU','1')
    monkeypatch.setattr(m.subprocess,'run',lambda *a,**k:pytest.fail('GPU tried to install dependencies'))
    with pytest.raises(ValueError,match='CPU'):
        m.prepared_runtime(tmp_path,tmp_path/'work',[],prepare_only=True)


def test_controls_overlap_and_failure_does_not_skip_later_cases(tmp_path):
    m=runtime()
    # The first two children must observe each other before either can exit.
    child=tmp_path/'child.py'
    child.write_text('''import pathlib,sys,time
root=pathlib.Path(sys.argv[1]); name=sys.argv[2]
(root/name).touch()
if name in ('first','second'):
    other='second' if name=='first' else 'first'
    for _ in range(300):
        if (root/other).exists(): break
        time.sleep(.01)
    else: raise RuntimeError('controls did not overlap')
sys.exit(7 if name=='first' else 0)
''')
    cases={name:[sys.executable,str(child),str(tmp_path),name] for name in ('first','second','third')}
    with pytest.raises(RuntimeError,match='first'):
        m.run_controls(cases,2,tmp_path,dict(),tmp_path/'out')
    report=json.loads((tmp_path/'out/control-status.json').read_text())
    assert {name:r['returncode'] for name,r in report.items()}=={'first':7,'second':0,'third':0}
    assert (tmp_path/'third').exists()


def test_memory_fit_rejects_unmeasured_or_oversubscribed_workers(monkeypatch):
    m=runtime()
    monkeypatch.setattr(m.subprocess,'check_output',lambda *a,**k:'24000, 23000\n')
    assert m.worker_count(2,9000)==2
    for workers,peak in ((2,0),(2,18000),(1,9000)):
        with pytest.raises(ValueError): m.worker_count(workers,peak)


def test_cpu_prepares_once_and_gpu_rejects_changed_table_or_input(tmp_path,monkeypatch):
    m=runtime()
    source=tmp_path/'source';work=tmp_path/'work';inputs=tmp_path/'inputs'
    inputs.mkdir();(inputs/'surface.nc').write_bytes(b'input')
    for name in ('package/pyproject.toml','apps/mars-calibration/pyproject.toml',
                 'apps/mars-calibration/constraints.txt','package/src/framework/physics/table.npz'):
        path=source/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'original')
    installed=tmp_path/'installed';installed.mkdir();(installed/'physics.py').write_text('pass')
    commands=[]
    def execute(args,**kwargs):
        commands.append(args)
        python=work/'venv/bin/python';python.parent.mkdir(parents=True,exist_ok=True);python.touch()
    monkeypatch.setattr(m.subprocess,'run',execute)
    monkeypatch.setattr(m.subprocess,'check_output',lambda args,**kwargs:
        json.dumps([str(installed)]) if args[1]=='-c' else 'jax==0.11.0')
    monkeypatch.setenv('EXPERIMENT_GPU','0')
    m.prepared_runtime(source,work,[inputs],prepare_only=True)
    assert len(commands)==3
    generated=source/'apps/mars-calibration/build/lib/mars_calibration/launch.py'
    generated.parent.mkdir(parents=True)
    generated.write_text('pass')
    monkeypatch.setenv('EXPERIMENT_GPU','1')
    m.prepared_runtime(source,work,[inputs],prepare_only=False)
    assert len(commands)==3
    for path in (source/'package/src/framework/physics/table.npz',inputs/'surface.nc',installed/'physics.py'):
        old=path.read_bytes();path.write_bytes(b'changed')
        with pytest.raises(ValueError,match='changed'):
            m.prepared_runtime(source,work,[inputs],prepare_only=False)
        path.write_bytes(old)
    monkeypatch.setattr(m.subprocess,'check_output',lambda *a,**k:'jax==different')
    with pytest.raises(ValueError,match='dependency versions changed'):
        m.prepared_runtime(source,work,[inputs],prepare_only=False)


@pytest.mark.parametrize('folder',['reviewer-validation','reviewer-surface-mass-transport','reviewer-multiday-calibration'])
def test_campaign_failure_blocks_analysis_and_calibration(tmp_path,monkeypatch,folder):
    import runpy
    m=runtime()
    monkeypatch.setitem(sys.modules,'reviewer_runtime',m)
    for key in ('SOURCE','WORK','RUN','OUTPUT'): monkeypatch.setenv('EXPERIMENT_'+key+'_DIR',str(tmp_path))
    monkeypatch.setenv('EXPERIMENT_GPU','1')
    monkeypatch.setattr(sys,'argv',['run.py','--gpu-memory-per-worker-mib','100'])
    monkeypatch.setattr(m,'prepared_runtime',lambda *a,**k:(Path(sys.executable),{}))
    monkeypatch.setattr(Path,'is_file',lambda path:True)
    monkeypatch.setattr(m,'worker_count',lambda *a:2)
    monkeypatch.setattr(m.subprocess,'check_output',lambda *a,**k:'GPU')
    class Monitor:
        def terminate(self): pass
        def wait(self): pass
    monkeypatch.setattr(m.subprocess,'Popen',lambda *a,**k:Monitor())
    def failed(cases,*args):
        assert len(cases)>=3
        raise RuntimeError('control failed')
    monkeypatch.setattr(m,'run_controls',failed)
    monkeypatch.setattr(m.subprocess,'run',lambda *a,**k:pytest.fail('dependent command ran after failure'))
    with pytest.raises(RuntimeError,match='control failed'):
        runpy.run_path(str(SCRIPT.parents[1]/'experiments'/folder/'run.py'),run_name='__main__')
    if folder=='reviewer-validation':
        monkeypatch.setattr(m,'run_controls',lambda *a:None)
        def complete(command,**kwargs):
            if 'calibration' in command:
                output=Path(command[command.index('--output')+1])
                output.mkdir()
                (output/'complete.json').write_text('{}')
        monkeypatch.setattr(m.subprocess,'run',complete)
        m.main('validation')
        assert (tmp_path/'calibration/complete.json').exists()
        assert not (tmp_path/'calibration').is_symlink()
