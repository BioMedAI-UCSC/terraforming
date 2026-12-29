"""CPU-prepared runtime and bounded parallel controls for reviewer campaigns."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'apps/mars-calibration'))
from mars_calibration.provenance import source_hashes
from run_reference_comparison import source_hashes as tree_hashes


def runtime_identity(source,inputs):
    identity=dict(source=source_hashes(source),inputs={})
    identity['dependencies']={name:hashlib.sha256((source/name).read_bytes()).hexdigest()
        for name in ('package/pyproject.toml','apps/mars-calibration/pyproject.toml',
                     'apps/mars-calibration/constraints.txt')}
    for directory in inputs:
        if not directory.is_dir(): raise FileNotFoundError(f'Stage inputs on CPU first: {directory}')
        identity['inputs'][str(directory)]=tree_hashes(directory)
        if not identity['inputs'][str(directory)]: raise ValueError(f'Empty input directory: {directory}')
    return identity


def prepared_runtime(source,work,inputs,*,prepare_only,extra_packages=()):
    if prepare_only and os.environ.get('EXPERIMENT_GPU')=='1':
        raise ValueError('Preparation requires a CPU-only job')
    work.mkdir(parents=True,exist_ok=True)
    ready=work/'reviewer-runtime.json'
    python=work/'venv/bin/python'
    with (work/'.prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not ready.exists() and not prepare_only:
            raise RuntimeError('Prepare this source and input bundle on a CPU-only job first')
        identity=runtime_identity(source,inputs)
        if extra_packages: identity['extra_packages']=list(extra_packages)
        if ready.exists():
            details=json.loads(ready.read_text())
            if details['identity']!=identity:
                raise ValueError('Prepared source, dependencies or inputs changed; use a new run ID')
            for directory,expected in details['installed'].items():
                if tree_hashes(Path(directory))!=expected:
                    raise ValueError('Prepared installed package changed; use a new run ID')
            packages=subprocess.check_output(['uv','pip','freeze','--python',str(python)],text=True)
            if packages!=details['packages']:
                raise ValueError('Prepared dependency versions changed; use a new run ID')
        else:
            subprocess.run(['uv','venv','--python','3.12',str(work/'venv')],check=True)
            subprocess.run(['uv','pip','install','--python',str(python),'-c',
                str(source/'apps/mars-calibration/constraints.txt'),
                str(source/'package')+'[gcm3d]',str(source/'apps/mars-calibration'),*extra_packages],check=True)
            subprocess.run(['uv','pip','check','--python',str(python)],check=True)
            env=dict(os.environ,JAX_PLATFORMS='cpu');env.pop('PYTHONPATH',None)
            installed=json.loads(subprocess.check_output([str(python),'-c',
                'import json,pathlib,src,mars_calibration; print(json.dumps([str(pathlib.Path(m.__file__).parent) for m in (src,mars_calibration)]))'],
                env=env,text=True))
            details=dict(identity=identity,installed={p:tree_hashes(Path(p)) for p in installed},
                packages=subprocess.check_output(['uv','pip','freeze','--python',str(python)],text=True))
            temporary=ready.with_suffix('.tmp')
            temporary.write_text(json.dumps(details,indent=2)+'\n');temporary.replace(ready)
        if not python.is_file(): raise RuntimeError('Prepared Python is missing; prepare on CPU with a new run ID')
    return python,details


def worker_count(requested,peak_mib):
    if requested<2 or not math.isfinite(peak_mib) or peak_mib<=0:
        raise ValueError('Use at least two workers and a measured positive GPU peak per worker')
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=memory.total,memory.free',
        '--format=csv,noheader,nounits'],text=True).strip().splitlines()
    if len(rows)!=1: raise ValueError('Reviewer campaigns require one visible GPU per job')
    total,free=map(float,rows[0].split(','))
    if requested*peak_mib>min(free,total*.9):
        raise ValueError('Measured worker peaks exceed free GPU memory with 10% reserve')
    return requested


def run_controls(cases,workers,source,env,output):
    output.mkdir(parents=True,exist_ok=True)
    results={}
    def execute(name,command):
        try:
            with (output/(name+'.log')).open('w') as log:
                code=subprocess.run(command,cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
            return dict(returncode=code,command=command)
        except OSError as error:
            return dict(returncode=None,error=str(error),command=command)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(execute,name,command):name for name,command in cases.items()}
        for future in as_completed(futures):
            results[futures[future]]=future.result()
            (output/'control-status.json').write_text(json.dumps(results,indent=2)+'\n')
    failed=[name for name,result in results.items() if result['returncode']!=0]
    if failed: raise RuntimeError('Controls failed; dependent analysis/calibration skipped: '+', '.join(failed))


def main(campaign):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--gpu-memory-per-worker-mib',type=float,
        help='measured peak for the largest control, including compilation')
    args=parser.parse_args()
    source=Path(os.environ['EXPERIMENT_SOURCE_DIR'])
    work=Path(os.environ['EXPERIMENT_WORK_DIR'])
    run=Path(os.environ['EXPERIMENT_RUN_DIR'])
    attempt=Path(os.environ['EXPERIMENT_OUTPUT_DIR'])
    inputs=Path('/work/reviewer-inputs')
    windows=Path('/work/reviewer-multiday-windows' if campaign=='multiday' else '/work/reviewer-windows')
    required=[inputs]+([windows] if campaign!='surface' else [])
    manifests=[inputs/'manifest.json']+([windows/'windows.json'] if campaign!='surface' else [])
    for path in manifests:
        if not path.is_file(): raise FileNotFoundError(f'Stage the input manifest on CPU first: {path}')
    python,details=prepared_runtime(source,work,required,prepare_only=args.prepare_only)
    (attempt/'runtime.json').write_text(json.dumps(details,indent=2)+'\n')
    if args.prepare_only: return
    if os.environ.get('EXPERIMENT_GPU')!='1': parser.error('Run controls on a GPU job after CPU preparation')
    if args.gpu_memory_per_worker_mib is None: parser.error('--gpu-memory-per-worker-mib is required for GPU execution')
    workers=worker_count(args.workers,args.gpu_memory_per_worker_mib)
    env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(source/'package'),str(source/'apps/mars-calibration')]),
        MPLCONFIGDIR=str(work/'matplotlib'),MPLBACKEND='Agg',JAX_PLATFORMS='cuda',
        JAX_ENABLE_X64='true',XLA_PYTHON_CLIENT_PREALLOCATE='false',
        XLA_PYTHON_CLIENT_MEM_FRACTION=str(.9/workers))
    (attempt/'execution.json').write_text(json.dumps(dict(workers=workers,
        measured_peak_per_worker_mib=args.gpu_memory_per_worker_mib,
        calibration_memory_fraction='.9' if campaign!='surface' else None,
        device=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total',
            '--format=csv'],text=True),
        numerical_environment={key:env.get(key) for key in ('JAX_PLATFORMS','JAX_ENABLE_X64',
            'XLA_FLAGS','XLA_PYTHON_CLIENT_PREALLOCATE','XLA_PYTHON_CLIENT_MEM_FRACTION')}),indent=2)+'\n')
    def command(script,*arguments): return [str(python),str(source/'scripts'/script),*map(str,arguments)]
    common=['--inputs',inputs,'--require-gpu','--resume']
    if campaign=='multiday':
        years=15.*88775.244/59356800.
        cases={name:command('run_reviewer_stability.py','timestep',*common,
            '--output',run/'polar-control'/name,'--dt',300,'--years',years,'--ls',270,*extra)
            for name,extra in (('clouds-on',[]),('finite-rate',['--no-atmospheric-saturation-adjustment']),
                               ('surface-only',['--no-atmospheric-condensation']))}
    else:
        cases={f'timestep-{dt}':command('run_reviewer_stability.py','timestep',*common,
            '--output',run/'studies'/f'timestep-{dt}','--dt',dt) for dt in (450,300,150)}
        if campaign=='validation':
            cases['ultra']=command('run_reviewer_stability.py','ultra',*common,'--output',run/'studies/ultra')
    # This monitor ends only when the campaign returns; it never limits computation.
    with (attempt/'gpu-utilization.csv').open('w') as log:
        monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,name,memory.used,utilization.gpu',
            '--format=csv','--loop=1'],stdout=log,stderr=subprocess.STDOUT)
        try:
            run_controls(cases,workers,source,env,attempt/'controls')
            if campaign!='multiday':
                subprocess.run(command('analyse_reviewer_timesteps.py',run/'studies','--output',run/'timestep-comparison.json'),
                    cwd=source,env=env,check=True)
            if campaign=='surface':
                subprocess.run(command('analyse_reviewer_fields.py',run/'studies','--output',run/'full-field-comparison'),
                    cwd=source,env=env,check=True)
            else:
                env['XLA_PYTHON_CLIENT_MEM_FRACTION']='.9'
                prefix='fit' if campaign=='multiday' else 'calibration'
                if campaign=='validation' and (run/'calibration/complete.json').exists(): return
                fit=run/f'{prefix}-attempt-{len(list(run.glob(prefix+"-attempt-*"))):03d}'
                extra=['--epsilons','1e-5','3e-6','1e-6'] if campaign=='multiday' else []
                subprocess.run(command('run_differentiable_experiments.py','calibration','--inputs',inputs,
                    '--manifest',windows/'windows.json','--output',fit,'--starts',3,'--updates',500,
                    '--max-evaluations',300,'--gtol','1e-6','--ftol','1e-12','--require-gpu',*extra),
                    cwd=source,env=env,check=True)
                if campaign=='validation': fit.rename(run/'calibration')
        finally:
            monitor.terminate();monitor.wait()
