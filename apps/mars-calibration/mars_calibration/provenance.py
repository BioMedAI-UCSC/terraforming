"""Portable hardware identity and byte-exact source snapshots for experiment runs."""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
import subprocess


def hardware(devices):
    model = platform.processor()
    if model.lower() in ('', 'arm', 'arm64', 'x86_64', 'amd64', 'i386'):
        model = None
    try:
        if platform.system() == 'Darwin':
            model = subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True,
                                            stderr=subprocess.DEVNULL,timeout=5).strip() or model
        elif platform.system() == 'Linux':
            for line in Path('/proc/cpuinfo').read_text().splitlines():
                if line.lower().startswith('model name'):
                    model=line.split(':',1)[1].strip()
                    break
    except (OSError,subprocess.SubprocessError):
        pass
    return dict(cpu_model=model,cpu_model_status='identified' if model else 'unavailable',
                architecture=platform.machine(),
                devices=[dict(id=str(d),platform=d.platform,kind=d.device_kind) for d in devices])


def source_files(root):
    """Science Python files and the numerical assets packaged with physics."""
    root=Path(root)
    paths={p for folder in ('scripts','package/src','apps/mars-calibration')
        for p in (root/folder).rglob('*.py')
        if not p.is_relative_to(root/'apps/mars-calibration/build')}
    physics=root/'package/src/framework/physics'
    paths.update(physics.glob('*.npz'))
    paths.update((physics/'licenses').glob('*.txt'))
    return sorted(paths)


def source_hashes(root):
    root=Path(root)
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files(root)}


def validate_resume_identity(path,identity):
    path=Path(path)
    if path.exists() and json.loads(path.read_text())['identity']!=identity:
        raise ValueError('source, inputs or numerical configuration changed; use a new output directory')


def snapshot_sources(root,output):
    """Keep science source and packaged asset bytes, including local changes.

    A commit ID and dirty=True do not identify the executed source. Restrict the
    snapshot to science-code directories; no environment variables or credentials
    are copied. Input data retains its separate hash/availability contract.
    """
    root,output=Path(root),Path(output)
    records=[]
    for source in source_files(root):
        relative=source.relative_to(root)
        target=output/'source-snapshot'/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        content=source.read_bytes()
        target.write_bytes(content)
        records.append(dict(path=str(relative),snapshot=str(target.relative_to(output)),
                            sha256=hashlib.sha256(content).hexdigest()))
    return records
