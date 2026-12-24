"""Bounded, offline inference search. Only --execute starts GPU work."""

import argparse
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path

from .config import RunConfig, configure, settings
from .decisions import Settings


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return number


def experiment_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        '--offload-mib', type=positive, help='Sweep expert placement; supply measured MiB per layer'
    )
    parser.add_argument(
        '--deep',
        action='store_true',
        help='Profile a separate cached reply with Nsight and perf before the clean control',
    )
    parser.add_argument(
        '--diagnose',
        action='store_true',
        help='Repeat a suspected hybrid bottleneck with scheduler counters',
    )
    parser.add_argument(
        '--quality',
        action='store_true',
        help='Run separate synthetic qualification checks at the end',
    )
    parser.add_argument(
        '--overhead',
        action='store_true',
        help='Compare baseline / full telemetry / baseline with identical guards',
    )
    parser.add_argument(
        '--monitored-first', action='store_true', help='Reverse the --overhead panel order'
    )


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ('server', 'model', 'draft', 'out'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--profile', help='Model name from the local settings.toml')
    parser.add_argument(
        '--history',
        action='store_true',
        help='Order eligible trials using matching local search records',
    )
    parser.add_argument(
        '--vram-limit-mib', type=positive, help='Maximum total GPU use; cannot raise local limit'
    )
    parser.add_argument(
        '--resume-from', type=Path, help='Interrupted run; write fresh controls to a new --out'
    )
    parser.add_argument('--engram', action='store_true', help='Qwen4 lazy embedding override')
    parser.add_argument('--cpu', type=int)
    parser.add_argument(
        '--value-cache',
        choices=('q8_0', 'q4_0'),
        default='q8_0',
        help='Initial V cache type for controlled repeats, profiling and quality checks',
    )
    parser.add_argument('--window', type=positive)
    parser.add_argument('--lengths', nargs='+', type=positive)
    parser.add_argument('--trials', type=int, choices=range(0, 11), default=3)
    parser.add_argument('--minutes', type=positive, default=30)
    parser.add_argument('--theory', help='Machine/model ceiling assumptions for this run')
    experiment_flags(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true', help='Run the approved workload')
    mode.add_argument('--json', action='store_true', help='Print a machine-readable plan only')
    return parser


def validate_modes(args: RunConfig) -> None:
    if (
        args.cpu < 0
        or list(args.lengths) != sorted(set(args.lengths))
        or args.lengths[-1] + 280 > args.window
    ):
        raise ValueError('require nonnegative CPU layers and increasing inputs with output reserve')
    if args.history and (not args.trials or args.overhead or args.offload_mib or args.resume_from):
        raise ValueError('--history requires a new ordinary search with positive trials')
    if args.monitored_first and not args.overhead:
        raise ValueError('--monitored-first requires --overhead')
    if args.overhead and (
        args.trials
        or len(args.lengths) != 1
        or args.deep
        or args.diagnose
        or args.quality
        or args.offload_mib
        or args.resume_from
    ):
        raise ValueError('--overhead requires --trials 0, one length and no other experiment modes')
    if args.offload_mib and (
        args.deep or args.resume_from or not args.cpu or not args.trials or len(args.lengths) != 1
    ):
        raise ValueError(
            'offload sweep needs a fresh single length, positive CPU layers and trials, without --deep'
        )
    if args.quality and args.lengths[-1] < 0.95 * args.window:
        raise ValueError('quality checks need a target of at least 95% of the window')


def parse_args() -> RunConfig:
    parser = arguments()
    raw = parser.parse_args()
    try:
        args = configure(raw, settings())
        validate_modes(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.execute and (issues := input_issues(args)):
        parser.error(', '.join(issues))
    return args


def input_issues(args: RunConfig) -> list[str]:
    issues = []
    for name in ('server', 'model', 'draft'):
        path = getattr(args, name)
        if path is not None and not path.is_file():
            issues.append(f'missing_{name}')
    if args.server.is_file() and not os.access(args.server, os.X_OK):
        issues.append('server_not_executable')
    if args.out.exists():
        issues.append('output_exists')
    if args.resume_from and not (args.resume_from / 'config.json').is_file():
        issues.append('missing_resume_config')
    if args.deep:
        issues.extend(f'missing_{tool}' for tool in ('nsys', 'perf') if not shutil.which(tool))
    return issues


def print_json_plan(args: RunConfig, base: Settings, issues: list[str], order: str | None) -> None:
    # Do not export the full profile: it contains absolute paths and free-form notes.
    print(
        json.dumps(
            {
                'schema_version': 1,
                'kind': 'plan',
                'run_id': args.out.name,
                'model': args.model.name,
                'server': args.server.name,
                'draft': args.draft.name if args.draft else None,
                'engram': args.engram,
                'initial': asdict(base),
                'window': args.window,
                'lengths': args.lengths,
                'trials': args.trials,
                'history': args.history,
                'minutes': args.minutes,
                'deep': args.deep,
                'diagnose': args.diagnose,
                'quality_requested': args.quality,
                'resume_id': args.resume_from.name if args.resume_from else None,
                'offload_mib': args.offload_mib,
                'overhead_order': order,
                'vram_limit_mib': args.vram_limit_mib,
                'min_free_mib': args.min_free_mib,
                'input_issues': issues,
                'hardware_checked': False,
                'executed': False,
            }
        )
    )


def print_plan(args: RunConfig, base: Settings) -> None:
    issues = input_issues(args)
    order = ('MBM' if args.monitored_first else 'BMB') if args.overhead else None
    if args.json:
        print_json_plan(args, base, issues, order)
        return
    print(
        f'Dry run: {base} {list(args.lengths)} candidate limit: {args.trials} minutes: {args.minutes}'
    )
    print(
        f'Window: {args.window} max used MiB: {args.vram_limit_mib} min free MiB: {args.min_free_mib}'
    )
    print(
        f'Model: {args.model.name} deep: {args.deep} diagnose: {args.diagnose} quality: {args.quality}'
    )
    if args.history:
        print('Use matching history to prioritize trials; all measurements will be fresh.')
    print('Output:', args.out)
    if order:
        print(f'Three panels: {order} (B = baseline, M = monitored). Hardware guards stay active.')
    if args.offload_mib:
        print(
            'Placement sweep:',
            args.offload_mib,
            'MiB/layer; may test lossy Q4 values if Q8 is too tight.',
        )
    if issues:
        print('Input issues:', ', '.join(issues))
