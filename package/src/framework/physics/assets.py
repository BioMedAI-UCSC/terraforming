"""Read packaged numerical tables with explicit path and recovery errors."""
from pathlib import Path
from zipfile import BadZipFile
import zlib

import numpy as np


def load_npz(path):
    path=Path(path)
    try:
        archive=np.load(path,allow_pickle=False)
        if not isinstance(archive,np.lib.npyio.NpzFile):
            raise ValueError('expected an NPZ archive')
        with archive:
            return {name:archive[name] for name in archive.files}
    except FileNotFoundError as error:
        raise FileNotFoundError(error.errno,
            'Missing physics asset; restore it from the pinned source or reinstall the package',str(path)) from error
    except OSError as error:
        raise OSError(error.errno,
            f'Cannot read physics asset; check the file path and permissions: {error.strerror}',str(path)) from error
    except (ValueError,EOFError,BadZipFile,zlib.error) as error:
        raise ValueError(f'Invalid physics asset {path}: {error}; '
            'restore it from the pinned source or reinstall the package') from error
