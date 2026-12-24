"""Private run metadata, not an agent or dashboard payload.

File stamps detect common changes without reading weights. A touch can invalidate a
match; replacing bytes while preserving size and mtime can go unnoticed. Library
search paths identify configuration, not the shared objects actually loaded.
"""

import hashlib
import json
import os
import re
import stat
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol


class Inputs(Protocol):
    @property
    def server(self) -> Path: ...

    @property
    def model(self) -> Path: ...

    @property
    def draft(self) -> Path | None: ...

    @property
    def library_dirs(self) -> tuple[Path, ...]: ...


@dataclass(frozen=True)
class FileStamp:
    path_id: str
    size_bytes: int | None
    mtime_ns: int | None


@dataclass(frozen=True)
class Provenance:
    schema: int
    architecture: str
    logical_cpus: int | None
    kernel_id: str
    python: str
    engine_id: str
    device_id: str
    gpu_memory_mib: int | None
    power_limit_w: float
    server: FileStamp
    model: tuple[FileStamp, ...]
    draft: tuple[FileStamp, ...]
    library_dir_ids: tuple[str, ...]


@dataclass(frozen=True)
class Environment:
    comparison_key: str
    provenance: Provenance


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8', 'surrogatepass')).hexdigest()


def _stamp(path: Path) -> FileStamp:
    identity = _digest(str(path))
    try:
        info = path.stat()
    except OSError:
        return FileStamp(identity, None, None)
    if not stat.S_ISREG(info.st_mode):
        return FileStamp(identity, None, None)
    return FileStamp(identity, info.st_size, info.st_mtime_ns)


def _weights(path: Path) -> tuple[FileStamp, ...]:
    # Construct expected siblings, including missing shards, without a glob.
    match = re.fullmatch(r'(.+)-(\d{5})-of-(\d{5})(\.gguf)', path.name, re.I)
    if not match:
        return (_stamp(path),)
    prefix, index, total, suffix = match.groups()
    if not 1 <= int(index) <= int(total):
        return (_stamp(path),)
    return tuple(
        _stamp(path.with_name(f'{prefix}-{part:05d}-of-{total}{suffix}'))
        for part in range(1, int(total) + 1)
    )


def _key(data: object) -> str:
    return _digest(json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False))


def _library_ids(args: Inputs | SimpleNamespace) -> tuple[str, ...]:
    configured = getattr(args, 'library_dirs', ())
    if configured:
        return tuple(_digest(str(p)) for p in configured)
    inherited = os.environ.get('LD_LIBRARY_PATH')
    if inherited is None:
        return ()
    # Empty and relative entries depend on the working directory.
    return tuple(_digest(os.path.abspath(p)) for p in re.split('[:;]', inherited))


def capture(args: Inputs | SimpleNamespace, engine: str, device: str, power: float) -> Environment:
    host = os.uname()
    memory = re.fullmatch(r'([0-9]{1,9})(?: MiB)?', device.rsplit(',', 1)[-1].strip())
    model = getattr(args, 'model', None)
    draft = getattr(args, 'draft', None)
    data = Provenance(
        schema=1,
        architecture=host.machine,
        logical_cpus=os.cpu_count(),
        kernel_id=_digest(host.sysname + ':' + host.release),
        python='.'.join(map(str, sys.version_info[:3])),
        engine_id=_digest(engine),
        device_id=_digest(device),
        gpu_memory_mib=int(memory[1]) if memory else None,
        power_limit_w=float(power),
        server=_stamp(Path(args.server)),
        model=_weights(Path(model)) if model else (),
        draft=_weights(Path(draft)) if draft else (),
        library_dir_ids=_library_ids(args),
    )
    return Environment(_key(asdict(data)), data)


def same_environment(left: object, right: object) -> bool:
    """Compare saved JSON or asdict results. Legacy records have no matching key."""
    if not isinstance(left, dict) or not isinstance(right, dict):
        return False
    data = left.get('provenance')
    if not isinstance(data, dict) or data.get('schema') != 1:
        return False
    if not data.get('model') or not data.get('gpu_memory_mib') or not data.get('logical_cpus'):
        return False
    try:
        files = [data['server'], *data['model'], *data['draft']]
        if any(f['size_bytes'] is None or f['mtime_ns'] is None for f in files):
            return False
    except (TypeError, KeyError):
        return False
    key = left.get('comparison_key')
    if not isinstance(key, str) or key != right.get('comparison_key'):
        return False
    try:
        return _key(data) == key == _key(right.get('provenance'))
    except (TypeError, ValueError):
        return False
