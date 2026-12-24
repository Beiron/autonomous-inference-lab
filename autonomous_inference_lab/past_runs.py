"""Read a bounded set of comparable search ledgers. Never execute saved settings."""

import json
import re
from pathlib import Path
from typing import Any

from .decisions import Settings
from .environment import same_environment
from .history import Signal, derive

# Bump when prompts, sampling or timing semantics change.
WORKLOAD_VERSION = 1
MAX_HISTORY = 20


def comparable(old: dict[str, Any], current: dict[str, Any]) -> bool:
    if any(old.get(k) for k in ('resume_from', 'offload_mib', 'overhead', 'deep', 'diagnose')):
        return False
    keys = (
        'initial',
        'window',
        'lengths',
        'engram',
        'min_free_mib',
        'vram_limit_mib',
        'workload_version',
    )
    return all(old.get(k) == current[k] for k in keys) and same_environment(
        old.get('environment'), current['environment']
    )


def read_signals(folder: Path, meta: dict[str, Any], base: Settings) -> tuple[Signal, ...]:
    config = folder / 'config.json'
    ledger = folder / 'ledger.jsonl'
    if not all(p.is_file() and not p.is_symlink() for p in (config, ledger)):
        return ()
    old = json.loads(config.read_text())
    if not isinstance(old, dict) or not comparable(old, meta):
        return ()
    with ledger.open() as stream:
        rows = [json.loads(line) for line in stream]
    for row in rows:
        if row['state'] == 'checked' and len(row['checks']) != 6:
            return ()
        if row['state'] == 'measured':
            audit = row['metrics']['audit']
            if audit['valid'] is not True or audit['errors']:
                return ()
            if any(warning != 'incomplete_decode_coverage' for warning in audit['warnings']):
                return ()
    return derive(rows, base, meta['lengths'][-1])


def prior_signals(out: Path, meta: dict[str, Any], base: Settings) -> tuple[Signal, ...]:
    folders = sorted(
        (
            p
            for p in out.parent.glob('auto-*')
            if p != out
            and not p.is_symlink()
            and re.fullmatch(r'auto-\d{8}-\d{6}', p.name)
            and p.is_dir()
        ),
        reverse=True,
    )
    signals: list[Signal] = []
    for folder in folders[:MAX_HISTORY]:
        try:
            signals.extend(read_signals(folder, meta, base))
        except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError):
            # Missing or damaged optional history cannot prevent a fresh experiment.
            continue
    return tuple(signals)
