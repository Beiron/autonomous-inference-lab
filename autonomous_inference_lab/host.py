"""Linux guest and llama-server counters. No application data or subprocesses."""

import os
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Thread:
    ticks: int
    start: int
    wait_ns: int | None = None
    switches: int | None = None


@dataclass(frozen=True)
class Host:
    at: float
    cores: list[tuple[int, int]]
    threads: dict[int, Thread]
    rss_mib: float
    available_mib: int
    total_mib: int
    minor: int
    major: int
    read_bytes: int | None
    write_bytes: int | None


def stat(path):
    return path.read_text().rsplit(')', 1)[1].split()


def read_thread(path, diagnostic):
    fields = stat(path / 'stat')
    wait, switches = None, None
    if diagnostic:
        try:
            _, wait, switches = map(int, (path / 'schedstat').read_text().split())
        except (OSError, ValueError):
            pass
    return Thread(int(fields[11]) + int(fields[12]), int(fields[19]), wait, switches)


def read_host(pid, diagnostic=False):
    proc = Path('/proc') / str(pid)
    cores = []
    for line in Path('/proc/stat').read_text().splitlines()[1:]:
        if not line.startswith('cpu'):
            break
        ticks = list(map(int, line.split()[1:9]))
        cores.append((sum(ticks), ticks[3] + ticks[4]))
    mem = {
        line.split(':')[0]: int(line.split()[1]) // 1024
        for line in Path('/proc/meminfo').read_text().splitlines()
        if line.startswith(('MemAvailable:', 'MemTotal:'))
    }
    threads = {}
    for path in (proc / 'task').iterdir():
        try:
            threads[int(path.name)] = read_thread(path, diagnostic)
        except (OSError, IndexError, ValueError):
            continue  # Short-lived workers can exit between enumeration and stat.
    fields = stat(proc / 'stat')
    try:
        io = {
            k.rstrip(':'): int(v) for k, v in map(str.split, (proc / 'io').read_text().splitlines())
        }
    except OSError:
        io = {}
    return Host(
        time.monotonic(),
        cores,
        threads,
        int(fields[21]) * os.sysconf('SC_PAGE_SIZE') / 2**20,
        mem['MemAvailable'],
        mem['MemTotal'],
        int(fields[7]),
        int(fields[9]),
        io.get('read_bytes'),
        io.get('write_bytes'),
    )


def rate(start, end, seconds):
    if start is not None and end is not None and end >= start:
        return round((end - start) / seconds, 3)
    return None


def deltas(a, b, diagnostic=False):
    dt = b.at - a.at
    cores = [
        round(100 * (1 - (idle - old_idle) / (ticks - old))) if ticks > old else None
        for (old, old_idle), (ticks, idle) in zip(a.cores, b.cores)
    ]
    pairs = [
        (tid, a.threads[tid], t)
        for tid, t in b.threads.items()
        if tid in a.threads and a.threads[tid].start == t.start
    ]
    hz = os.sysconf('SC_CLK_TCK')
    workers = {str(tid): round(100 * (t.ticks - prev.ticks) / hz / dt, 1) for tid, prev, t in pairs}
    result = dict(
        core_pct=cores,
        thread_pct=workers,
        rss_mib=round(b.rss_mib, 1),
        available_mib=b.available_mib,
        total_mib=b.total_mib,
        minor_faults_s=rate(a.minor, b.minor, dt),
        major_faults_s=rate(a.major, b.major, dt),
        read_mib_s=rate(a.read_bytes, b.read_bytes, dt * 2**20),
        write_mib_s=rate(a.write_bytes, b.write_bytes, dt * 2**20),
    )
    if diagnostic:
        valid = [
            (prev, t) for _, prev, t in pairs if prev.wait_ns is not None and t.wait_ns is not None
        ]
        if valid:
            result['sched_wait_ms_s'] = round(
                sum(t.wait_ns - prev.wait_ns for prev, t in valid) / dt / 1e6, 2
            )
            result['switches_s'] = round(sum(t.switches - prev.switches for prev, t in valid) / dt)
    return result


def sample(pid, previous, diagnostic):
    start = time.monotonic()
    try:
        current = read_host(pid, diagnostic)
        result = deltas(previous, current, diagnostic) if previous else {}
        result['host_probe_ms'] = round((time.monotonic() - start) * 1000, 3)
        return current, result
    except (OSError, IndexError, ValueError, KeyError):
        return None, {}  # Optional Linux counters must not disable the GPU guard.
