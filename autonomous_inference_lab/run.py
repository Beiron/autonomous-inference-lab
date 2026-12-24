"""Bounded, offline inference search. Only --execute starts GPU work."""

import argparse
import fcntl
import json
import os
import signal
import shutil
import subprocess as sp
import time
from dataclasses import asdict, replace
from pathlib import Path

from .config import configure, settings
from .decisions import Limits, verdict
from .offload import sweep
from .overhead import workload
from .panel import append
from .report import report
from .server import Settings, gpu, run_panel
from .telemetry import Hint, Phase, hybrid_signal, hypothesis


def candidates(base, free, growth_ok):
    # One change from the incumbent; avoid approaching the guard for a speed gain.
    if growth_ok and base.cpu and free >= 1200:
        yield replace(base, cpu=base.cpu-1)
    if base.depth and (growth_ok or base.depth > 1):
        yield replace(base, depth=1 if base.depth == 2 else 2)
    if base.value == 'q8_0':
        yield replace(base, value='q4_0')
    if base.depth:
        for depth in (3, 0, 4):
            if depth != base.depth and (growth_ok or depth < base.depth):
                yield replace(base, depth=depth)
    if growth_ok and base.ubatch < base.batch and free >= 1024:
        yield replace(base, ubatch=min(base.batch, base.ubatch*2))
    if base.threads > 2:
        yield replace(base, threads=base.threads-2)


def trace_candidate(base, free, deep, growth_ok):
    # Frequent round trips suggest a placement test, not a diagnosis of CPU stalls.
    if not deep or not deep['large_ms'] or not base.cpu:
        return None
    ms = sum(p['ms'] for p in deep['pairs'] if p['before']=='D→H' and p['after']=='H→D'
             and p['submission']=='late')
    if ms < deep['large_ms'] / 2:
        return None
    if growth_ok and free >= 1200:
        return replace(base, cpu=base.cpu-1)
    if base.threads + 2 <= (os.cpu_count() or 1):
        return replace(base, threads=base.threads+2)
    return None


def prioritized(base, control, limits, deep=None):
    phases = control.phases or {}
    hint = hypothesis(phases.get(Phase.DECODE), base.cpu, control.min_free)
    if hint == Hint.LIMIT:
        return
    # Screen against measured variation, not an estimate of the new allocation.
    growth_ok = limits.allows(control.peak_used, control.min_free, extra=128)
    if experiment := trace_candidate(base, control.min_free, deep, growth_ok):
        yield experiment
    if hint == Hint.HYBRID and base.threads > 2:
        yield replace(base, threads=base.threads-2)
    if hint in (Hint.CAPACITY, Hint.MEMORY) and base.value == 'q8_0':
        yield replace(base, value='q4_0')
    yield from candidates(base, control.min_free, growth_ok)


def search(base, lengths, budget, measure, record, limits, previous=(), deep=None):
    for target in lengths:
        control = measure(base, target, 'curve')
    seen, misses = {base, *previous}, 0
    for _ in range(budget):
        trial = next((c for c in prioritized(base, control, limits, deep) if c not in seen), None)
        deep = None  # The trace describes this control, not later configurations.
        if trial is None:
            break
        seen.add(trial)
        before = control
        result = measure(trial, lengths[-1], 'candidate')
        control = measure(base, lengths[-1], 'control')
        decision = verdict(before, result, control)
        if decision == 'provisional improvement':
            repeat = measure(trial, lengths[-1], 'confirmation')
            after = measure(base, lengths[-1], 'control')
            decision = verdict(control, repeat, after)
            if decision == 'provisional improvement':
                base, misses = trial, 0
                control = measure(base, lengths[-1], 'new-control')
            else:
                control = after
        if decision != 'provisional improvement':
            misses += 1
        record(trial, decision, base)
        if misses == 3:
            break
    return base


def resume(folder, meta):
    old = json.loads((folder / 'config.json').read_text())
    if old.get('overhead'):
        raise ValueError('restart an overhead comparison with fresh controls')
    if old.get('offload_mib'):
        raise ValueError('restart a placement sweep with fresh controls')
    for key in ('model', 'draft', 'server', 'engine', 'device', 'power', 'window', 'lengths', 'engram', 'initial'):
        if old[key] != meta[key]:
            raise ValueError(f'cannot resume: changed {key}')
    for key in ('vram_limit_mib', 'min_free_mib'):
        if old.get(key) != meta.get(key):
            raise ValueError(f'cannot resume: changed {key}')
    base, seen = Settings(**old['initial']), set()
    lengths = list(meta['lengths'])
    for line in (folder / 'ledger.jsonl').read_text().splitlines(keepends=True):
        if not line.endswith('\n'):
            break
        row = json.loads(line)
        if row['state'] == 'resumed':
            base = Settings(**row['incumbent'])
            seen = {Settings(**item) for item in row['seen']}
            lengths = row['lengths']
        if row['state'] == 'finished':
            raise ValueError('cannot resume a finished run')
        if row['state'] == 'decision':
            seen.update((base, Settings(**row['tested'])))
            base = Settings(**row['incumbent'])
        if row['state'] == 'measured' and '-curve-' in row['run'] and row['target'] in lengths[:-1]:
            lengths.remove(row['target'])
    # Never carry timings across interruptions. Always remeasure the target control.
    return base, seen, lengths


def execute(args, base):
    folder = args.out
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    args.power = gpu().limit
    deadline = time.monotonic() + 60 * args.minutes
    ledger = folder / 'ledger.jsonl'
    meta = dict(vars(args), initial=asdict(base))
    meta['engine'] = sp.check_output([str(args.server), '--version'], stderr=sp.STDOUT,
                                     text=True, timeout=15).strip()
    meta['device'] = sp.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total',
                                     '--format=csv,noheader'], text=True).strip()
    metadata = json.dumps(meta, default=str, indent=2)
    seen, lengths = set(), args.lengths
    if args.resume_from:
        base, seen, lengths = resume(args.resume_from, json.loads(metadata))
    (folder / 'config.json').write_text(metadata)
    if args.resume_from:
        append(ledger, dict(state='resumed', incumbent=asdict(base), lengths=lengths,
                            seen=[asdict(item) for item in seen]))
    (folder / 'PLAN.md').write_text(f'# Decode search\n\n{args.minutes} minutes maximum. '
                                    'Controls bracket every candidate. No preset installation.\n')
    (folder / 'THEORY.md').write_text(args.theory + '\n')
    counter, last = 0, None
    reference = None

    def measure(config, target, role):
        nonlocal counter, last, reference
        counter += 1
        run = folder / f'{counter:03}-{role}-{target}'
        run.mkdir()
        entry = dict(run=run.name, target=target, settings=asdict(config),
                     started_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        append(ledger, dict(entry, state='started'))
        print(run.name, config, flush=True)
        try:
            values = run_panel(args, config, target, run, deadline, role)
            if role in ('baseline', 'monitored'):
                replies = workload(run)
                if reference is not None and replies != reference:
                    raise ValueError('overhead workload changed: output, token counts or cache behavior')
                reference = replies
        except (Exception, KeyboardInterrupt) as exc:
            append(ledger, dict(entry, state='invalid', reason=str(exc)))
            raise
        if role == 'quality':
            append(ledger, dict(entry, state='checked', checks=values.checks, arithmetic=values.arithmetic))
        else:
            state = 'profiled' if role in ('diagnostic', 'trace') else 'measured'
            append(ledger, dict(entry, state=state, metrics=asdict(values)))
            last = values
        print(f'{run.name} recorded', flush=True)
        return values

    def record(trial, decision, incumbent):
        append(ledger, dict(state='decision', tested=asdict(trial), reason=decision, incumbent=asdict(incumbent)))
        print(decision, flush=True)

    try:
        if getattr(args, 'overhead', False):
            outer, middle = ('monitored', 'baseline') if args.monitored_first else ('baseline', 'monitored')
            for role in (outer, middle, outer):
                measure(base, lengths[-1], role)
            append(ledger, dict(state='finished', incumbent=asdict(base), qualified=False))
            print('Overhead comparison complete. No tuning performed.', flush=True)
            return
        limits = Limits(args.vram_limit_mib, args.min_free_mib)
        if args.offload_mib:
            best = sweep(base, lengths[-1], args.trials, args.offload_mib, measure, record, verdict, limits)
        else:
            deep = measure(base, lengths[-1], 'trace').deep if args.deep else None
            best = search(base, lengths, args.trials, measure, record, limits, seen, deep)
        if last is None:
            raise RuntimeError('missing control measurement')
        decode = (last.phases or {}).get(Phase.DECODE)
        hint = hypothesis(decode, best.cpu, last.min_free)
        if args.diagnose and hybrid_signal(decode, best.cpu) and hint != Hint.LIMIT:
            measure(best, lengths[-1], 'diagnostic')
        elif args.diagnose:
            append(ledger, dict(state='skipped', reason=f'Scheduler diagnostic not selected: {hint}'))
        # A speed win earns a fresh quality screen, not permission to install.
        smoke = None
        if args.quality or (best != Settings(**meta['initial']) and lengths[-1] >= .95 * args.window):
            smoke = all(measure(best, lengths[-1], 'quality').checks.values())
        append(ledger, dict(state='finished', incumbent=asdict(best), smoke_passed=smoke, qualified=False))
    finally:
        if ledger.exists():
            (folder / 'summary.md').write_text(report(folder) + '\n')
    print('Finished. Not qualified for installation.', flush=True)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('server', 'model', 'draft', 'out'):
        parser.add_argument('--'+name, type=Path)
    parser.add_argument('--profile', help='Model name from the local settings.toml')
    parser.add_argument('--vram-limit-mib', type=positive, help='Maximum total GPU use; cannot raise local limit')
    parser.add_argument('--resume-from', type=Path, help='Interrupted run; write fresh controls to a new --out')
    parser.add_argument('--engram', action='store_true', help='Qwen4 lazy embedding override')
    parser.add_argument('--cpu', type=int)
    parser.add_argument('--value-cache', choices=('q8_0','q4_0'), default='q8_0',
                        help='Initial V cache type for controlled repeats, profiling and quality checks')
    parser.add_argument('--window', type=positive)
    parser.add_argument('--lengths', nargs='+', type=positive)
    parser.add_argument('--trials', type=int, choices=range(0,11), default=3)
    parser.add_argument('--minutes', type=positive, default=30)
    parser.add_argument('--theory', help='Machine/model ceiling assumptions for this run')
    parser.add_argument('--offload-mib', type=positive, help='Sweep expert placement; supply measured MiB per layer')
    parser.add_argument('--deep', action='store_true', help='Profile a separate cached reply with Nsight and perf before the clean control')
    parser.add_argument('--diagnose', action='store_true', help='Repeat a suspected hybrid bottleneck with scheduler counters')
    parser.add_argument('--quality', action='store_true', help='Run separate synthetic qualification checks at the end')
    parser.add_argument('--overhead', action='store_true', help='Compare baseline / full telemetry / baseline with identical guards')
    parser.add_argument('--monitored-first', action='store_true', help='Reverse the --overhead panel order')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    try:
        configure(args, settings())
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.cpu < 0 or args.lengths != sorted(set(args.lengths)) or args.lengths[-1]+280 > args.window:
        parser.error('require nonnegative CPU layers and increasing inputs with output reserve')
    if args.monitored_first and not args.overhead:
        parser.error('--monitored-first requires --overhead')
    if args.overhead and (args.trials or len(args.lengths) != 1 or args.deep or args.diagnose or args.quality
                          or args.offload_mib or args.resume_from):
        parser.error('--overhead requires --trials 0, one length and no other experiment modes')
    if args.offload_mib and (args.deep or args.resume_from or not args.cpu or not args.trials or len(args.lengths)!=1):
        parser.error('offload sweep needs a fresh single length, positive CPU layers and trials, without --deep')
    if args.quality and args.lengths[-1] < .95 * args.window:
        parser.error('quality checks need a target of at least 95% of the window')
    base = Settings(args.cpu, 2 if args.draft else 0, value=args.value_cache)
    if not args.execute:
        print('Dry run:', base, args.lengths, 'candidate limit:', args.trials, 'minutes:', args.minutes)
        print('Window:', args.window, 'max used MiB:', args.vram_limit_mib, 'min free MiB:', args.min_free_mib)
        print('Output:', args.out)
        if args.overhead:
            order = 'monitored, baseline, monitored' if args.monitored_first else 'baseline, monitored, baseline'
            print(f'Three panels: {order}. Hardware guards stay active.')
        if args.offload_mib:
            print('Placement sweep:', args.offload_mib, 'MiB/layer; may test lossy Q4 values if Q8 is too tight.')
        return
    if args.deep and not all(shutil.which(tool) for tool in ('nsys','perf')):
        parser.error('--deep requires nsys and perf')
    for path in (args.server, args.model, args.draft):
        if path is not None and not path.is_file():
            parser.error('missing input file')
    if args.profile and args.library_dirs:
        os.environ['LD_LIBRARY_PATH'] = os.pathsep.join(map(str, args.library_dirs))
    os.umask(0o077)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with open('/tmp/inference-hillclimb.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, base)


if __name__ == '__main__':
    main()
