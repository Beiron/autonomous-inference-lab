"""Local-only settings. Never discover configuration from a checkout or run directory."""

import os
import time
import tomllib
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Profile:
    server: Path
    model: Path
    theory: str
    draft: Path | None = None
    engram: bool = False
    cpu: int = 0
    window: int = 131072
    library_dirs: tuple[Path, ...] = ()


def local_path(raw: object) -> Path:
    if not isinstance(raw, str) or not Path(raw).expanduser().is_absolute():
        raise ValueError('local paths must be absolute or start with ~/')
    return Path(raw).expanduser()


def xdg(name: str, default: str) -> Path:
    base = Path(os.environ.get(name, ''))
    return (base if base.is_absolute() else Path.home() / default) / 'autonomous-inference-lab'


def settings() -> dict[str, Any]:
    path = xdg('XDG_CONFIG_HOME', '.config') / 'settings.toml'
    try:
        with path.open('rb') as f:
            data = tomllib.load(f)
    except FileNotFoundError:
        return {}
    if data.keys() - {'runs', 'vram_limit_mib', 'min_free_mib', 'models'}:
        raise ValueError('unknown setting in settings.toml')
    return data


def run_root(data: dict[str, Any]) -> Path:
    return (
        local_path(data['runs'])
        if 'runs' in data
        else xdg('XDG_DATA_HOME', '.local/share') / 'runs'
    )


def parse_profile(data: dict[str, Any], name: str) -> Profile:
    models = data.get('models', {})
    if not isinstance(models, dict) or not isinstance(models.get(name), dict):
        raise ValueError(f'unknown local model profile: {name}')
    row = models[name].copy()
    if row.keys() - set(Profile.__annotations__) or not {'server', 'model', 'theory'} <= row.keys():
        raise ValueError('check profile fields: server, model and theory are required')
    for key in ('server', 'model', 'draft'):
        if key in row:
            row[key] = local_path(row[key])
    dirs = row.get('library_dirs', [])
    if not isinstance(dirs, list) or any(
        not isinstance(d, str) or ':' in d or ';' in d for d in dirs
    ):
        raise ValueError('library_dirs must be an array of absolute paths')
    row['library_dirs'] = tuple(map(local_path, dirs))
    profile = Profile(**row)
    if (
        type(profile.cpu) is not int
        or profile.cpu < 0
        or type(profile.window) is not int
        or profile.window < 1024
    ):
        raise ValueError('invalid CPU layer count or window')
    if (
        type(profile.engram) is not bool
        or not isinstance(profile.theory, str)
        or not profile.theory.strip()
    ):
        raise ValueError('engram must be boolean and theory must be nonempty text')
    return profile


@dataclass(frozen=True)
class RunConfig:
    server: Path
    model: Path
    draft: Path | None
    out: Path
    profile: str | None
    theory: str
    engram: bool
    cpu: int
    value_cache: str
    vram_limit_mib: int
    min_free_mib: int
    window: int
    lengths: tuple[int, ...]
    trials: int
    minutes: int
    resume_from: Path | None
    offload_mib: int | None
    deep: bool
    diagnose: bool
    quality: bool
    overhead: bool
    monitored_first: bool
    execute: bool
    json: bool
    history: bool
    library_dirs: tuple[Path, ...] = ()


def configure(args: Namespace, data: dict[str, Any]) -> RunConfig:
    if args.profile:
        if args.server or args.model or args.draft:
            raise ValueError('do not mix --profile with explicit server, model or draft paths')
        profile = parse_profile(data, args.profile)
        args.server, args.model, args.draft = profile.server, profile.model, profile.draft
        args.engram = args.engram or profile.engram
        args.theory = args.theory or profile.theory
        if args.cpu is None:
            args.cpu = profile.cpu
        args.window = args.window or profile.window
        args.library_dirs = profile.library_dirs
    if not (args.server and args.model and args.theory):
        raise ValueError('provide --profile or --server, --model and --theory')
    args.cpu = args.cpu if args.cpu is not None else 0
    args.window = args.window or 131072
    if args.window < 1024:
        raise ValueError('window must be at least 1024 tokens')
    if not args.lengths:
        target = min(args.window - 512, args.window * 130000 // 131072)
        args.lengths = [n for n in (4096, 8192, 16384, 32768, 65536, 98304) if n < target] + [
            target
        ]
    args.out = args.out or run_root(data) / time.strftime('auto-%Y%m%d-%H%M%S')
    args.out = args.out.resolve()
    if args.out.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError('keep run data outside the repository')
    cap = data.get('vram_limit_mib', args.vram_limit_mib)
    reserve = data.get('min_free_mib', 1024)
    if type(cap) is not int or cap <= 0 or type(reserve) is not int or reserve <= 0:
        raise ValueError(
            'provide a positive vram_limit_mib or --vram-limit-mib and positive min_free_mib'
        )
    args.vram_limit_mib = min(cap, args.vram_limit_mib or cap)
    args.min_free_mib = reserve
    args.lengths = tuple(args.lengths)
    return RunConfig(**vars(args))
