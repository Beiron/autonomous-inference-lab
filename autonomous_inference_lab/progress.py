"""Read-only terminal monitor for a local inference search. No GPU or network calls."""

import argparse
import json
from pathlib import Path
import re
import sys
import time

from .config import run_root, settings
from .report import describe, report
from .telemetry import live_hint, value


def entries(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines(keepends=True) if line.endswith('\n')]


def snapshot(folder, now):
    ledger = folder / 'ledger.jsonl'
    rows = entries(ledger)
    last = rows[-1] if rows else {}
    state = last.get('state')
    trials = json.loads((folder / 'config.json').read_text())['trials']
    judged = sum(r['state'] == 'decision' for r in rows)
    lines = [folder.name, f'Candidates judged: {judged} / {trials} maximum']
    if state in ('finished', 'invalid'):
        return '\n'.join([*lines, report(folder, latest_only=True)]), True
    updated = (ledger if ledger.exists() else folder).stat().st_mtime
    if state == 'started':
        run = folder / last['run']
        lines.extend([last['run'], describe(last['settings'])])
        gpu = run / 'gpu.jsonl'
        samples = entries(gpu)
        panel = entries(run / 'requests.jsonl') or entries(run / 'panel.jsonl')
        if samples:
            updated = max(updated, gpu.stat().st_mtime)
            s = samples[-1]
            lines.append(f"GPU: {s['busy']}%   VRAM free: {s['free']} MiB   Clock: {s['clock']} MHz")
            if 'phase' in s:
                lines.append(f"Stage: {s['phase']}   Server CPU: {value(s['cpu_cores'])} cores   "
                             f"GPU memory busy: {value(s['memory_busy'])}%   {value(s['watts'])} W   "
                             f"{value(s['temperature'])} °C")
                lines.append(f"PCIe RX/TX: {value(s['rx_mib_s'])}/{value(s['tx_mib_s'])} MiB/s   "
                             f"Power limit active: {s['power_limited']}   Thermal limit: {s['thermal_limited']}")
                if 'rss_mib' in s:
                    lines.append(f"RSS: {s['rss_mib']:g} MiB   Guest available: {s['available_mib']} MiB   "
                                 f"Read/write: {value(s['read_mib_s'])}/{value(s['write_mib_s'])} MiB/s   "
                                 f"Major faults/s: {value(s['major_faults_s'])}")
                if 'sched_wait_ms_s' in s:
                    lines.append(f"Run queue: {s['sched_wait_ms_s']:g} thread-ms/s   "
                                 f"Timeslices/s: {s['switches_s']}")
                if hint := live_hint(samples, last['settings']['cpu']):
                    lines.append(hint)
        if '-quality-' in last['run']:
            checks = entries(run/'checks.jsonl')
            lines.append(f"Quality: {len(checks)}/6 completed; {sum(not r['passed'] for r in checks)} failed")
        elif panel:
            lines.append(f'Timed replies: {len(panel)-1}/6')
        else:
            log = run / 'server.log'
            counts = re.findall(r'prompt processing, n_tokens =\s*(\d+)', log.read_text(errors='replace')) if log.exists() else []
            lines.append(f"Prefill: {int(counts[-1]):,} / {last['target']:,} tokens" if counts else 'Loading or processing input')
    age = max(0, int(now-updated))
    lines.append(f'Last update: {age}s ago' if age < 20 else f'STALE: no update for {age}s. Check the process.')
    if rows:
        lines.insert(0, report(folder, latest_only=True))
    return '\n'.join(lines), age >= 20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, nargs='?')
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    root = run_root(settings())
    folder = args.folder or max((p.parent for p in root.glob('auto-*/config.json')),
                                key=lambda p: (p/'config.json').stat().st_mtime, default=None)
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
