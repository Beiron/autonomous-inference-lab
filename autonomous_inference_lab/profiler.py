"""An isolated process-tree CUDA trace and perf counters for one cached reply."""

import json
import os
import select
import signal
import subprocess as sp
import time
from contextlib import contextmanager, suppress

from .gaps import extract

TRACE_REQUEST = 3
PERF_EVENTS = ('cycles', 'instructions', 'cache-references', 'cache-misses')


def counters(path):
    values = {}
    for line in path.read_text().splitlines():
        parts = line.split(';')
        if len(parts) < 5 or parts[2].split(':')[0] not in PERF_EVENTS:
            continue
        if float(parts[4]) < 95:
            raise ValueError('CPU counters multiplexed for too much of the request')
        values[parts[2].split(':')[0]] = int(parts[0])
    if not values.get('cycles') or set(values) != set(PERF_EVENTS):
        raise ValueError('missing perf counters')
    return values


class Target:
    """The server is a grandchild of nsys. Never signal a launcher or a reused PID."""

    def __init__(self, pid):
        self.pid = pid
        self.fd = os.pidfd_open(pid)

    def poll(self):
        return 0 if select.select([self.fd], [], [], 0)[0] else None

    def send_signal(self, sig):
        if self.poll() is None:
            signal.pidfd_send_signal(self.fd, sig)

    def wait(self, timeout):
        if not select.select([self.fd], [], [], timeout)[0]:
            raise TimeoutError('profiled server did not drain')


def environment():
    return {k: os.environ[k] for k in ('HOME', 'PATH', 'LD_LIBRARY_PATH') if k in os.environ} | {
        'LC_ALL': 'C'
    }


def nsys(session, action, log, *args):
    sp.run(
        ['nsys', action, '--session=' + session, *args],
        env=environment(),
        stdout=log,
        stderr=log,
        timeout=90,
        check=True,
    )


def shutdown(proc, folder):
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGINT)
    until = time.monotonic() + 120
    pulse = folder / 'shutdown'
    while True:
        left = until - time.monotonic()
        if left <= 0:
            raise TimeoutError('server shutdown timed out')
        try:
            proc.wait(timeout=min(5, left))
            return
        except (sp.TimeoutExpired, TimeoutError):
            # Keep the monitor informed while waiting for the server to drain.
            with suppress(OSError):
                pulse.touch()


@contextmanager
def launched(cmd, folder, log, session):
    if not session:
        proc = sp.Popen(cmd, stdout=log, stderr=log)
        try:
            yield proc
        finally:
            shutdown(proc, folder)
        return
    with profiled_server(cmd, folder, log, session) as target:
        yield target


@contextmanager
def profiled_server(cmd, folder, log, session):
    pidfile = folder / 'target.pid'
    # The shell records its PID and immediately replaces itself with the server.
    args = [
        'nsys',
        'launch',
        '--session-new=' + session,
        '--trace=cuda',
        '--cuda-graph-trace=node',
        '/bin/sh',
        '-c',
        'echo $$ > "$1"; shift; exec "$@"',
        'sh',
        str(pidfile),
        *cmd,
    ]
    launcher = sp.Popen(args, env=environment(), stdout=log, stderr=log)
    target = None
    try:
        for _ in range(150):
            if pidfile.exists() and pidfile.stat().st_size:
                target = Target(int(pidfile.read_text()))
                break
            if launcher.poll() is not None:
                break
            time.sleep(0.1)
        if not target:
            raise RuntimeError('Nsight server launch failed')
        yield target
    finally:
        if target:
            try:
                shutdown(target, folder)
            finally:
                os.close(target.fd)
        elif launcher.poll() is None:
            nsys(session, 'shutdown', log, '--kill=2')
        launcher.wait(timeout=60)


def start_perf(proc, folder, log):
    events = ','.join(e + ':u' for e in PERF_EVENTS)
    return sp.Popen(
        [
            'perf',
            'stat',
            '-x',
            ';',
            '-e',
            events,
            '-p',
            str(proc.pid),
            '-o',
            str(folder / 'perf.txt'),
        ],
        env=environment(),
        stdout=log,
        stderr=log,
    )


def capture(api, session, folder, proc, log):
    def profiled(route, body=None, *, index=-1):
        if route != 'completion' or index != TRACE_REQUEST:
            return api(route, body, index=index)
        nsys(
            session,
            'start',
            log,
            '--sample=process-tree',
            '--cpuctxsw=process-tree',
            '--sampling-period=16000000',
            '--backtrace=none',
            '--export=sqlite',
            '--output=' + str((folder / 'inference').resolve()),
        )
        try:
            perf = start_perf(proc, folder, log)
            try:
                time.sleep(0.2)
                if perf.poll() is not None:
                    raise RuntimeError('perf failed to attach')
                return api(route, body, index=index)
            finally:
                if perf.poll() is None:
                    perf.send_signal(signal.SIGINT)
                perf.wait(timeout=10)
        finally:
            if proc.poll() is None:
                nsys(session, 'stop', log)

    return profiled


def analyze(folder, trace):
    data = extract(folder / 'inference.sqlite', trace.events, TRACE_REQUEST, trace.pid)
    data['perf'] = counters(folder / 'perf.txt')
    groups = data.pop('cpu_samples')
    (folder / 'cpu-gaps.json').write_text(json.dumps(groups))
    data['dot_samples'] = {
        side: dict(dot=counts.get('GGML dot products', 0), total=sum(counts.values()))
        for side, counts in groups.items()
    }
    return data
