"""Read-only terminal monitor for a local inference search. No GPU or network calls."""

import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import run_root, settings
from .decisions import Phase, Settings
from .failures import diagnose
from .phases import live_hint, value
from .report import describe, report


def entries(path):
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text().splitlines(keepends=True)
        if line.endswith('\n')
    ]


@dataclass(frozen=True)
class Progress:
    rows: list[dict]
    samples: list[dict]
    age: int
    state: str
    trials: int
    judged: int
    shutdown: bool


def read_progress(folder, now):
    ledger = folder / 'ledger.jsonl'
    rows = entries(ledger)
    last = rows[-1] if rows else {}
    state = last.get('state', 'starting')
    trials = json.loads((folder / 'config.json').read_text())['trials']
    judged = sum(r['state'] == 'decision' for r in rows)
    updated = (ledger if ledger.exists() else folder).stat().st_mtime
    samples = []
    shutdown = False
    if state == 'started':
        if not re.fullmatch(r'\d+-[a-z-]+-\d+', last['run']):
            raise ValueError('invalid panel name')
        gpu = folder / last['run'] / 'gpu.jsonl'
        pulse = gpu.with_name('shutdown')
        shutdown = pulse.exists()
        if shutdown:
            updated = max(updated, pulse.stat().st_mtime)
        else:
            samples = entries(gpu)
            if samples:
                updated = max(updated, gpu.stat().st_mtime)
    age = max(0, int(now - updated))
    if state not in ('finished', 'invalid'):
        state = 'stale' if age >= 20 else 'running' if rows else 'starting'
    return Progress(rows, samples, age, state, trials, judged, shutdown)


@dataclass(frozen=True)
class Measurement:
    panel: str
    input_tokens: int
    decode_tps: float
    prefill_tps: float
    follow_ms: float
    min_free_mib: int
    reply_tokens: int | None
    sampled_replies: int | None
    telemetry_warning: bool | None


def parse_measurement(row: dict) -> Measurement:
    metrics = row['metrics']
    audit = metrics.get('audit') or {}
    return Measurement(
        row['run'],
        row['target'],
        metrics['decode'],
        metrics['prefill'],
        metrics['follow_ms'],
        metrics['min_free'],
        audit.get('reply_tokens'),
        audit.get('sampled_replies'),
        bool(audit['warnings']) if audit else None,
    )


def agent_status(folder, progress: Progress):
    last = progress.rows[-1] if progress.rows else {}
    phase = progress.samples[-1].get('phase') if progress.samples else None
    incumbent = next((r['incumbent'] for r in reversed(progress.rows) if 'incumbent' in r), None)
    # Never include arbitrary error text, raw requests, paths or profiler data.
    result = {
        'schema_version': 1,
        'kind': 'status',
        'run_id': folder.name,
        'state': progress.state,
        'heartbeat_age_s': progress.age,
        'phase': Phase.SHUTDOWN if progress.shutdown else phase if phase in set(Phase) else None,
        'panel': last.get('run') if last.get('state') == 'started' else None,
        'stop_requested': (folder / 'STOP').exists(),
        'comparisons': progress.judged,
        'trial_budget': progress.trials,
        'qualified': False,
        'measurements': [
            asdict(parse_measurement(r)) for r in progress.rows if r['state'] == 'measured'
        ],
        'smoke_passed': last.get('smoke_passed') if progress.state == 'finished' else None,
        'incumbent': {k: incumbent[k] for k in Settings.__annotations__ if k in incumbent}
        if incumbent
        else None,
        'evidence': [name for name in ('ledger.jsonl', 'summary.md') if (folder / name).is_file()],
    }
    if progress.state == 'invalid':
        failure = diagnose(last.get('reason', ''))
        result['failure'] = failure.code
        result['advice'] = failure.advice
    return result


def sample_lines(samples, cpu_layers):
    s = samples[-1]
    lines = [f'GPU: {s["busy"]}%   VRAM free: {s["free"]} MiB   Clock: {s["clock"]} MHz']
    if 'phase' not in s:
        return lines
    lines.append(
        f'Stage: {s["phase"]}   Server CPU: {value(s["cpu_cores"])} cores   '
        f'GPU memory busy: {value(s["memory_busy"])}%   {value(s["watts"])} W   '
        f'{value(s["temperature"])} °C'
    )
    lines.append(
        f'PCIe RX/TX: {value(s["rx_mib_s"])}/{value(s["tx_mib_s"])} MiB/s   '
        f'Power limit active: {s["power_limited"]}   Thermal limit: {s["thermal_limited"]}'
    )
    if 'rss_mib' in s:
        lines.append(
            f'RSS: {s["rss_mib"]:g} MiB   Guest available: {s["available_mib"]} MiB   '
            f'Read/write: {value(s["read_mib_s"])}/{value(s["write_mib_s"])} MiB/s   '
            f'Major faults/s: {value(s["major_faults_s"])}'
        )
    if 'sched_wait_ms_s' in s:
        lines.append(
            f'Run queue: {s["sched_wait_ms_s"]:g} thread-ms/s   Timeslices/s: {s["switches_s"]}'
        )
    if hint := live_hint(samples, cpu_layers):
        lines.append(hint)
    return lines


def panel_progress(run, target):
    if '-quality-' in run.name:
        checks = entries(run / 'checks.jsonl')
        return f'Quality: {len(checks)}/6 completed; {sum(not r["passed"] for r in checks)} failed'
    panel = entries(run / 'requests.jsonl') or entries(run / 'panel.jsonl')
    if panel:
        return f'Timed replies: {len(panel) - 1}/6'
    log = run / 'server.log'
    counts = (
        re.findall(r'prompt processing, n_tokens =\s*(\d+)', log.read_text(errors='replace'))
        if log.exists()
        else []
    )
    return (
        f'Prefill: {int(counts[-1]):,} / {target:,} tokens'
        if counts
        else 'Loading or processing input'
    )


def snapshot(folder, now):
    progress = read_progress(folder, now)
    lines = [folder.name, f'Candidates judged: {progress.judged} / {progress.trials} maximum']
    if progress.state in ('finished', 'invalid'):
        return '\n'.join([*lines, report(folder, latest_only=True)]), True
    if progress.rows:
        lines.insert(0, report(folder, latest_only=True))
        last = progress.rows[-1]
        if progress.shutdown:
            lines.append('Stage: shutdown · waiting for server exit')
        elif last['state'] == 'started':
            lines.extend([last['run'], describe(last['settings'])])
            if progress.samples:
                lines.extend(sample_lines(progress.samples, last['settings']['cpu']))
            lines.append(panel_progress(folder / last['run'], last['target']))
    age = progress.age
    lines.append(
        f'Last update: {age}s ago'
        if age < 20
        else f'STALE: no update for {age}s. Check the process.'
    )
    return '\n'.join(lines), progress.state == 'stale'


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('folder', type=Path, nargs='?')
    parser.add_argument('--once', action='store_true')
    parser.add_argument(
        '--json', action='store_true', help='Read one explicit run directory for an agent'
    )
    args = parser.parse_args()
    if args.json:
        if not args.folder or not args.once:
            parser.error('--json requires a run directory and --once')
        try:
            progress = read_progress(args.folder, time.time())
            print(json.dumps(agent_status(args.folder, progress), allow_nan=False))
        except (ValueError, KeyError, TypeError, OSError):
            parser.error('run data unavailable or malformed')
        return
    folder = args.folder
    if not folder:
        root = run_root(settings())
        folder = max(
            (p.parent for p in root.glob('auto-*/config.json')),
            key=lambda p: (p / 'config.json').stat().st_mtime,
            default=None,
        )
    if not folder:
        parser.error('no local inference run found')
    while True:
        text, done = snapshot(folder, time.time())
        clear = sys.stdout.isatty() and not args.once
        print(('\033[2J\033[H' if clear else '') + text, flush=True)
        if done or args.once:
            return
        time.sleep(2)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
