"""Persist identical backend responses for the same original bytes and parameters.

Both interactive and collection requests use these same endpoints. Cancelled searches
and exceptions are never cached. A code/model/device change creates a new namespace.
"""
from functools import lru_cache, wraps
import gzip
import hashlib
import inspect
import json
import os
from pathlib import Path
from threading import Lock, get_ident

_guard = Lock()
_locks = {}


@lru_cache(maxsize=1)
def revision():
    digest = hashlib.sha256()
    root = Path(__file__).parents[1]
    # These callers schedule/export requests; they do not compute API responses.
    orchestration = {"app/ui_batch.py", "app/ui_client.py", "app/rank.py"}
    for path in sorted([*root.rglob('*.py'), *root.joinpath('app/static').glob('*.js'), *Path('models').glob('*')]):
        if path.is_relative_to(root) and path.relative_to(root).as_posix() in orchestration:
            continue
        if path.is_file():
            digest.update(str(path.relative_to(root) if path.is_relative_to(root) else path).encode())
            digest.update(path.read_bytes())
    digest.update(os.environ.get('BIO_SCANNER_DEVICE', 'cpu').encode())
    digest.update(os.environ.get('BIO_SCANNER_GPU_REVISION', '').encode())
    for path in (Path('requirements.txt'), Path('/usr/local/nfiq2/bin/nfiq2')):
        if path.is_file():
            digest.update(path.read_bytes())
    return digest.hexdigest()[:20]


def cached(namespace):
    def decorate(function):
        signature = inspect.signature(function)

        @wraps(function)
        def call(*args, **kwargs):
            directory = os.environ.get('BIO_SCANNER_CACHE_DIR')
            if not directory:
                return function(*args, **kwargs)
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            data = bound.arguments['data']
            if isinstance(data, bytes):
                content = data
            else:
                position = data.tell()
                data.seek(0)
                content = data.read()
                data.seek(position)
            params = {k: repr(v.profile) if k == 'detector' and hasattr(v, 'profile') else v
                      for k, v in bound.arguments.items() if k not in {'data', 'cancelled', 'pose_refiner'}}
            key = hashlib.sha256(content + json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()
            path = Path(directory) / revision() / namespace / key[:2] / (key + '.json.gz')
            with _guard:
                lock = _locks.setdefault(str(path), Lock())
            with lock:
                if path.is_file():
                    try:
                        with gzip.open(path, 'rt') as handle:
                            return json.load(handle)
                    except (OSError, ValueError, EOFError):
                        path.unlink(missing_ok=True)
                result = function(*args, **kwargs)
                cancelled = bound.arguments.get('cancelled')
                if cancelled is None or not cancelled.is_set():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_suffix(f'.{os.getpid()}-{get_ident()}.tmp')
                    with gzip.open(temporary, 'wt', compresslevel=1) as handle:
                        json.dump(result, handle)
                    temporary.replace(path)
                return result
        return call
    return decorate
