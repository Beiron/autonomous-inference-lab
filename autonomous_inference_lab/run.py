"""Bounded, offline inference search. Only --execute starts GPU work."""

import fcntl
import json
import os
import signal
import subprocess as sp
import time
from dataclasses import asdict, dataclass, field
from functools import partial

from .cli import parse_args, print_plan
from .decisions import Comparison, Limits, Metrics, Phase, RunResult, Settings, Verdict, verdict
from .device import gpu
from .environment import capture, same_environment
from .failures import diagnose
from .history import ordered
from .offload import sweep
from .overhead import workload
from .panel import append
from .past_runs import WORKLOAD_VERSION, prior_signals
from .phases import Hint, hybrid_signal, hypothesis
from .proposals import prioritized
from .report import report
from .server import run_panel


def search(base, lengths, budget, measure, record, limits, previous=(), deep=None, signals=()):
    for target in lengths:
        control = measure(base, target, 'curve')
    seen, misses = {base, *previous}, 0
    cpu_count = os.cpu_count() or 1
    for _ in range(budget):
        eligible = prioritized(base, control, limits, cpu_count, deep)
        trial = next((c for c in ordered(base, eligible, signals) if c not in seen), None)
        deep = None  # The trace describes this control, not later configurations.
        if trial is None:
            break
        seen.add(trial)
        before = control
        result = measure(trial, lengths[-1], 'candidate')
        control = measure(base, lengths[-1], 'control')
        decision = verdict(before, result, control)
        if decision == Verdict.WIN:
            repeat = measure(trial, lengths[-1], 'confirmation')
            after = measure(base, lengths[-1], 'control')
            decision = verdict(control, repeat, after)
            if decision == Verdict.WIN:
                base, misses = trial, 0
                control = measure(base, lengths[-1], 'new-control')
            else:
                control = after
        if decision != Verdict.WIN:
            misses += 1
        record(trial, decision, base)
        if misses == 3:
            break
    return base


def validate_resume(old, meta):
    if 'environment' in old and not same_environment(old['environment'], meta.get('environment')):
        raise ValueError('cannot resume: changed environment or input files')
    if old.get('workload_version') != meta.get('workload_version'):
        raise ValueError('cannot resume: changed workload version')
    if old.get('overhead'):
        raise ValueError('restart an overhead comparison with fresh controls')
    if old.get('offload_mib'):
        raise ValueError('restart a placement sweep with fresh controls')
    for key in (
        'model',
        'draft',
        'server',
        'engine',
        'device',
        'power',
        'window',
        'lengths',
        'engram',
        'initial',
    ):
        if old[key] != meta[key]:
            raise ValueError(f'cannot resume: changed {key}')
    for key in ('vram_limit_mib', 'min_free_mib'):
        if old.get(key) != meta.get(key):
            raise ValueError(f'cannot resume: changed {key}')


def resume(folder, meta):
    old = json.loads((folder / 'config.json').read_text())
    validate_resume(old, meta)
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


@dataclass
class Session:
    power: float
    deadline: float
    counter: int = 0
    reference: list[tuple[object, ...]] | None = None
    measurements: dict[Settings, Metrics] = field(default_factory=dict)


def metadata(args, base, power):
    engine = sp.check_output(
        [str(args.server), '--version'], stderr=sp.STDOUT, text=True, timeout=15
    ).strip()
    device = sp.check_output(
        ['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
        text=True,
        timeout=5,
    ).strip()
    meta = dict(
        vars(args),
        initial=asdict(base),
        power=power,
        engine=engine,
        device=device,
        workload_version=WORKLOAD_VERSION,
        environment=asdict(capture(args, engine, device, power)),
    )
    return json.loads(json.dumps(meta, default=str))


def prepare(args, base, power):
    folder = args.out
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    ledger = folder / 'ledger.jsonl'
    saved = metadata(args, base, power)
    signals = prior_signals(folder, saved, base) if getattr(args, 'history', False) else ()
    saved['history_signals'] = [asdict(item) for item in signals]
    seen, lengths = set(), args.lengths
    if args.resume_from:
        base, seen, lengths = resume(args.resume_from, saved)
    (folder / 'config.json').write_text(json.dumps(saved, indent=2))
    if args.resume_from:
        append(
            ledger,
            dict(
                state='resumed',
                incumbent=asdict(base),
                lengths=lengths,
                seen=[asdict(item) for item in seen],
            ),
        )
    (folder / 'PLAN.md').write_text(
        f'# Decode search\n\n{args.minutes} minutes maximum. '
        'Controls bracket every candidate. No preset installation.\n'
    )
    (folder / 'THEORY.md').write_text(args.theory + '\n')
    return base, seen, lengths, signals


def record_panel(args, session: Session, config, target, role):
    session.counter += 1
    run = args.out / f'{session.counter:03}-{role}-{target}'
    run.mkdir()
    ledger = args.out / 'ledger.jsonl'
    entry = dict(
        run=run.name,
        target=target,
        settings=asdict(config),
        started_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    )
    append(ledger, dict(entry, state='started'))
    print(run.name, config, flush=True)
    try:
        values = run_panel(args, config, target, run, session.deadline, role, power=session.power)
        if role in ('baseline', 'monitored'):
            replies = workload(run)
            if session.reference is not None and replies != session.reference:
                raise ValueError(
                    'overhead workload changed: output, token counts or cache behavior'
                )
            session.reference = replies
    except (Exception, KeyboardInterrupt) as exc:
        failure = diagnose(str(exc))
        append(ledger, dict(entry, state='invalid', reason=str(exc), failure=failure.code))
        raise
    if role == 'quality':
        append(
            ledger, dict(entry, state='checked', checks=values.checks, arithmetic=values.arithmetic)
        )
    else:
        state = 'profiled' if role in ('diagnostic', 'trace') else 'measured'
        append(ledger, dict(entry, state=state, metrics=asdict(values)))
        if state == 'measured':
            session.measurements[config] = values
    print(f'{run.name} recorded', flush=True)
    return values


def record_decision(ledger, trial: Settings, decision: Verdict, incumbent: Settings):
    append(ledger, dict(state='decision', **asdict(Comparison(trial, decision, incumbent))))
    print(decision, flush=True)


def finish(args, initial, best, last: Metrics, target, measure):
    ledger = args.out / 'ledger.jsonl'
    decode = (last.phases or {}).get(Phase.DECODE)
    hint = hypothesis(decode, best.cpu, last.min_free)
    if args.diagnose and hybrid_signal(decode, best.cpu) and hint != Hint.LIMIT:
        measure(best, target, 'diagnostic')
    elif args.diagnose:
        append(ledger, dict(state='skipped', reason=f'Scheduler diagnostic not selected: {hint}'))
    smoke = None
    if args.quality or (best != initial and target >= 0.95 * args.window):
        smoke = all(measure(best, target, 'quality').checks.values())
    append(ledger, dict(state='finished', **asdict(RunResult(best, smoke))))


def execute(args, initial):
    session = Session(gpu().limit, time.monotonic() + 60 * args.minutes)
    folder = args.out
    ledger = folder / 'ledger.jsonl'
    base, seen, lengths, signals = prepare(args, initial, session.power)
    measure = partial(record_panel, args, session)
    record = partial(record_decision, ledger)
    try:
        if getattr(args, 'overhead', False):
            outer, middle = (
                ('monitored', 'baseline') if args.monitored_first else ('baseline', 'monitored')
            )
            for role in (outer, middle, outer):
                measure(base, lengths[-1], role)
            append(ledger, dict(state='finished', **asdict(RunResult(base))))
            print('Overhead comparison complete. No tuning performed.', flush=True)
            return
        limits = Limits(args.vram_limit_mib, args.min_free_mib)
        if args.offload_mib:
            best = sweep(
                base, lengths[-1], args.trials, args.offload_mib, measure, record, verdict, limits
            )
        else:
            deep = measure(base, lengths[-1], 'trace').deep if args.deep else None
            best = search(base, lengths, args.trials, measure, record, limits, seen, deep, signals)
        # Offload sweeps can finish with the original control rather than the winner.
        finish(args, initial, best, session.measurements[best], lengths[-1], measure)
    finally:
        if ledger.exists():
            (folder / 'summary.md').write_text(report(folder) + '\n')
    print('Finished. Not qualified for installation.', flush=True)


def main():
    args = parse_args()
    base = Settings(args.cpu, 2 if args.draft else 0, value=args.value_cache)
    if not args.execute:
        print_plan(args, base)
        return
    if args.profile and args.library_dirs:
        os.environ['LD_LIBRARY_PATH'] = os.pathsep.join(map(str, args.library_dirs))
    os.umask(0o077)
    # A shell's background SIG_IGN survives exec and can make the server ignore graceful shutdown.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with open('/tmp/inference-hillclimb.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, base)


if __name__ == '__main__':
    main()
