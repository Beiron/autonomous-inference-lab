"""Read-only, loopback-only view of local inference experiments."""

import argparse
import json
import re
import time
from collections.abc import Callable
from datetime import datetime
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .config import run_root, settings
from .decisions import PhaseStats
from .demo import demo
from .failures import diagnose
from .observations import decode_evidence, observations
from .phases import hypothesis, live_hint
from .progress import entries

PORT = 8765
COUNTERS = (
    'busy',
    'cpu_cores',
    'watts',
    'free',
    'clock',
    'memory_busy',
    'temperature',
    'rx_mib_s',
    'tx_mib_s',
    'rss_mib',
    'available_mib',
    'total_mib',
    'read_mib_s',
    'write_mib_s',
    'minor_faults_s',
    'major_faults_s',
    'sched_wait_ms_s',
    'switches_s',
    'memory_clock',
    'power_limited',
    'thermal_limited',
    'core_pct',
)


def history(root):
    return sorted(
        (
            p
            for p in root.glob('auto-*')
            if re.fullmatch(r'auto-\d{8}-\d{6}', p.name)
            and not p.is_symlink()
            and (p / 'ledger.jsonl').is_file()
            and (p / 'config.json').is_file()
        ),
        reverse=True,
    )


def panel_time(panel, row, samples):
    if row.get('started_at'):
        return datetime.fromisoformat(row['started_at']).strftime('%Y-%m-%d  %H:%M:%S')
    if not samples:
        return 'Time unavailable'
    # Older ledgers recorded only monotonic seconds. The last GPU write anchors the sample span.
    span = samples[-1]['elapsed'] - samples[0]['elapsed']
    first = datetime.fromtimestamp((panel / 'gpu.jsonl').stat().st_mtime - span)
    try:
        run = datetime.strptime(panel.parent.name, 'auto-%Y%m%d-%H%M%S')
    except ValueError:
        return 'Time unavailable'
    if not 0 <= (first - run).total_seconds() < 86400:
        return 'Time unavailable'
    return first.strftime('≈ %Y-%m-%d  %H:%M:%S')


def panel_insight(metrics, row, samples, status):
    if status == 'invalid':
        return diagnose(row.get('reason', '')).advice
    decode = (metrics.get('phases') or {}).get('decode')
    insight = ''
    if decode:
        stats = PhaseStats(**decode)
        clue = hypothesis(stats, row['settings']['cpu'], metrics['min_free'])
        insight = f'Decode hypothesis: {clue}.'
    if status in ('measured', 'profiled'):
        insight = ' '.join([insight, *decode_evidence(samples)]).strip()
    return insight


def timeline(events, samples):
    origin = events[0]['timestamp'] if events else samples[0]['elapsed'] if samples else 0
    # Use panel-local worker numbers rather than exposing process IDs to the browser.
    workers = list(dict.fromkeys(tid for s in samples for tid in s.get('thread_pct', {})))
    points = [
        [
            round(s['elapsed'] - origin, 2),
            s.get('phase'),
            *[s.get(k) for k in COUNTERS],
            [s.get('thread_pct', {}).get(t) for t in workers],
        ]
        for s in samples
    ]
    phases = [[round(e['timestamp'] - origin, 3), e['phase']] for e in events]
    return points, phases


def panel_status(panel, row, samples):
    if row['state'] != 'started':
        return row['state'], ''
    if (panel / 'shutdown').exists():
        pulse = panel / 'shutdown'
        hint = 'Shutdown: waiting for server exit'
    else:
        pulse = panel / 'gpu.jsonl' if samples else panel.parent / 'ledger.jsonl'
        hint = (
            live_hint(samples, row['settings']['cpu'])
            if samples and samples[-1].get('phase')
            else ''
        )
    return ('stale', '') if time.time() - pulse.stat().st_mtime > 20 else ('running', hint)


def panel_data(folder, row):
    panel = folder / row['run']
    samples = entries(panel / 'gpu.jsonl')
    events = entries(panel / 'phases.jsonl')
    points, phases = timeline(events, samples)
    metrics = row.get('metrics', {})
    groups = panel / 'cpu-gaps.json'
    if metrics.get('deep') and groups.is_file():
        metrics['deep']['cpu_samples'] = json.loads(groups.read_text())
    status, hint = panel_status(panel, row, samples)
    insight = panel_insight(metrics, row, samples, status)
    requests = entries(panel / 'requests.jsonl')
    extra = metrics.get('observations') or observations(requests, events, samples)
    checks = {c['name']: c['passed'] for c in entries(panel / 'checks.jsonl')}
    return dict(
        name=row['run'],
        target=row['target'],
        settings=row['settings'],
        status=status,
        insight=insight,
        start_label=panel_time(panel, row, samples),
        sampled_replies=(metrics.get('audit') or {}).get('sampled_replies'),
        extra=extra,
        checks=checks,
        host=metrics.get('host'),
        phaseStats=metrics.get('phases'),
        deep=metrics.get('deep'),
        decode=metrics.get('decode'),
        prefill=metrics.get('prefill'),
        follow=metrics.get('follow_ms'),
        free=metrics.get('min_free'),
        points=points,
        phases=phases,
        hint=hint if status == 'running' else '',
    )


def panel_rows(rows):
    return {row['run']: row for row in rows if re.fullmatch(r'\d+-[a-z-]+-\d+', row.get('run', ''))}


@lru_cache(maxsize=256)
def run_summary(folder, modified_ns, size):
    # Cache only the sidebar fields. Old logs need a one-time read to estimate start times.
    result = []
    for name, row in panel_rows(entries(folder / 'ledger.jsonl')).items():
        panel = folder / name
        samples = [] if row.get('started_at') else entries(panel / 'gpu.jsonl')
        result.append(
            dict(
                name=name,
                target=row['target'],
                status=row['state'],
                start_label=panel_time(panel, row, samples),
                decode=row.get('metrics', {}).get('decode'),
                passed=sum(row.get('checks', {}).values()),
            )
        )
    return result


def sidebar(folders, selected):
    summaries = {}
    for folder in folders:
        if folder == selected:
            continue
        try:
            stat = (folder / 'ledger.jsonl').stat()
            summaries[folder.name] = run_summary(folder, stat.st_mtime_ns, stat.st_size)
        except (OSError, ValueError, KeyError, TypeError):
            # A damaged historical run must not take the live display offline.
            summaries[folder.name] = None
    return summaries


def snapshot(root, selected=None):
    folders = history(root)
    if not folders:
        return {'runs': []}
    folder = next((p for p in folders if p.name == selected), folders[0])
    config = json.loads((folder / 'config.json').read_text())
    rows = entries(folder / 'ledger.jsonl')
    panels = panel_rows(rows)
    decisions = [row['reason'] for row in rows if row['state'] == 'decision']
    model = re.sub(r'(-\d+-of-\d+)?\.gguf$', '', Path(config['model']).name)
    data = [panel_data(folder, r) for r in panels.values()]
    state = rows[-1]['state'] if rows else 'starting'
    if state not in ('finished', 'invalid') and data:
        state = (
            data[-1]['status'] if data[-1]['status'] in ('running', 'stale') else 'between panels'
        )
    return dict(
        runs=[p.name for p in folders],
        history=sidebar(folders, folder),
        selected=folder.name,
        model=model,
        window=config['window'],
        gpu=config['device'].split(',')[0],
        panels=data,
        status=state,
        trials=config['trials'],
        decisions=decisions,
    )


def page(data, live=False):
    template = Path(__file__).with_name('lab.html')
    html = template.read_text().replace('/*STYLE*/', template.with_suffix('.css').read_text())
    html = html.replace('/*NAVIGATION*/', template.with_name('lab-navigation.js').read_text())
    html = html.replace('/*SCRIPT*/', template.with_suffix('.js').read_text())
    payload = json.dumps(data, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    return html.replace('/*LIVE*/false', json.dumps(live)).replace('/*DATA*/null', payload)


class Dashboard(ThreadingHTTPServer):
    load_data: Callable[[str | None], dict]


class Handler(BaseHTTPRequestHandler):
    server: Dashboard

    def do_GET(self):
        port = self.server.server_port
        if self.headers.get('Host') not in (f'127.0.0.1:{port}', f'localhost:{port}'):
            return self.send_error(403)
        url = urlsplit(self.path)
        if url.path not in ('/', '/data'):
            return self.send_error(404)
        try:
            data = self.server.load_data(parse_qs(url.query).get('run', [None])[0])
            if url.path == '/':
                body, mime = page(data, live=True), 'text/html'
            else:
                body, mime = json.dumps(data, allow_nan=False), 'application/json'
        except (ValueError, KeyError, OSError):
            return self.send_error(503, 'Run data unavailable')
        content = body.encode()
        self.send_response(200)
        self.send_header('Content-Type', mime + '; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header(
            'Content-Security-Policy',
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'",
        )
        self.send_header('Content-Length', str(len(content)))
        self.end_headers()
        self.wfile.write(content)


def make_server(port, *, demo_only):
    if demo_only:

        def load_data(selected):
            return demo()
    else:
        root = run_root(settings())

        def load_data(selected):
            return snapshot(root, selected)

    server = Dashboard(('127.0.0.1', port), Handler)
    server.load_data = load_data
    return server


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo', action='store_true', help='Show synthetic data only on port 8766')
    args = parser.parse_args()
    with make_server(PORT + int(args.demo), demo_only=args.demo) as server:
        print(f'Autonomous Inference Lab: http://127.0.0.1:{server.server_port}/', flush=True)
        server.serve_forever()
