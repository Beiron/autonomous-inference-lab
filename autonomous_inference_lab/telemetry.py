"""Local phase boundaries and sampled counters; no prompt or credential capture."""

import ctypes as ct
import json
import os
import time
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from statistics import median


from .decisions import Phase, PhaseStats


def cpu_seconds(pid):
    # /proc stat starts with PID and a parenthesized name which can include spaces.
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf('SC_CLK_TCK')
    except (OSError, IndexError, ValueError):
        return None


@dataclass(frozen=True)
class Boundary:
    phase: Phase
    request: int
    timestamp: float
    cpu: float | None


@dataclass
class Trace:
    pid: int
    events: list[Boundary] = field(default_factory=list)

    def mark(self, phase, request=0):
        self.events.append(Boundary(phase, request, time.monotonic(), cpu_seconds(self.pid)))

    def save(self, folder):
        with (folder / 'phases.jsonl').open('x') as out:
            for event in self.events:
                out.write(json.dumps(asdict(event)) + '\n')


def pcie_reader():
    # NVML exposes short device-wide samples in KiB/s, not a byte counter.
    try:
        lib = ct.CDLL('libnvidia-ml.so.1')
        read = lib.nvmlDeviceGetPcieThroughput
        handle = ct.c_void_p()
        if lib.nvmlInit_v2():
            return None
        if lib.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(handle)):
            lib.nvmlShutdown()
            return None
    except (OSError, AttributeError):
        return None
    return lib, handle, read


def transfer(reader, direction):
    if reader is None:
        return None
    _, handle, read = reader
    value = ct.c_uint()
    if read(handle, direction, ct.byref(value)):
        return None
    return round(value.value / 1024, 1)


def summarize(events, samples):
    result = {}
    for phase in (Phase.LOAD, Phase.PREFILL, Phase.FOLLOW, Phase.DECODE):
        intervals = [(a, b) for a, b in zip(events, events[1:]) if a.phase == phase]
        if not intervals:
            continue
        seconds = sum(b.timestamp - a.timestamp for a, b in intervals)
        cores = None
        if seconds > 0 and all(a.cpu is not None and b.cpu is not None for a, b in intervals):
            cores = round(sum(b.cpu - a.cpu for a, b in intervals) / seconds, 2)
        # Do not assign a sample that straddled a boundary to either phase.
        rows = [s for s in samples if s['phase'] == phase]
        result[phase] = phase_stats(rows, cores, round(seconds, 3))
    return result


def phase_stats(rows, cores, seconds):
    fields = ('busy', 'memory_busy', 'watts', 'clock', 'temperature', 'rx_mib_s', 'tx_mib_s',
              'power_limited', 'thermal_limited')
    return PhaseStats(seconds=seconds, cpu_cores=cores, samples=len(rows),
                      **{key: aggregate(rows, key) for key in fields})


def aggregate(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    if not values:
        return None
    return sum(values) if key.endswith('_limited') else median(values)


class Hint(StrEnum):
    CAPACITY = 'memory headroom below 1 GiB: test a smaller KV cache'
    SPARSE = 'insufficient phase samples'
    LIMIT = 'clock limit observed: check thermal/power conditions before tuning'
    HYBRID = 'possible CPU/offload wait: compare expert placement or CPU threads'
    MEMORY = 'frequent GPU memory activity: test KV precision; bandwidth not measured'
    UNKNOWN = 'unresolved: compare drafting depth or profile kernel gaps'


def hybrid_signal(stats, cpu_layers):
    return bool(stats and stats.samples >= 3 and stats.busy is not None and stats.busy < 75
                and cpu_layers and stats.cpu_cores is not None and stats.cpu_cores >= 1)


def hypothesis(stats, cpu_layers, free):
    if not stats or stats.samples < 3:
        return Hint.SPARSE
    if stats.thermal_limited or stats.power_limited:
        return Hint.LIMIT
    if free < 1024:
        return Hint.CAPACITY
    if hybrid_signal(stats, cpu_layers):
        return Hint.HYBRID
    if stats.memory_busy is not None and stats.memory_busy >= 85:
        return Hint.MEMORY
    return Hint.UNKNOWN


def live_hint(samples, cpu_layers):
    phase = samples[-1]['phase']
    if phase not in (Phase.DECODE, Phase.PREFILL):
        return ''
    rows = [r for r in samples if r['phase'] == phase][-10:]
    stats = phase_stats(rows, aggregate(rows, 'cpu_cores'), rows[-1]['elapsed']-rows[0]['elapsed'])
    return f'{phase} · last {len(rows)} samples: {hypothesis(stats, cpu_layers, min(r["free"] for r in rows))}'


def value(number):
    return '—' if number is None else f'{number:g}'


def phase_report(stats):
    lines = ['Stage | Total s | CPU cores | GPU % | Mem busy % | W | MHz | °C | PCIe RX/TX MiB/s | Power/heat flags | Samples',
             '---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:']
    for phase, s in stats.items():
        columns = [s['seconds'], s['cpu_cores'], s['busy'], s['memory_busy'], s['watts'], s['clock'], s['temperature']]
        lines.append(' | '.join([phase, *map(value, columns),
                                f"{value(s['rx_mib_s'])}/{value(s['tx_mib_s'])}",
                                f"{value(s['power_limited'])}/{value(s['thermal_limited'])}", str(s['samples'])]))
    return '\n'.join(lines)
