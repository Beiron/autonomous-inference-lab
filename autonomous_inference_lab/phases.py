"""Interpret recorded phase boundaries and samples without accessing the host."""

from dataclasses import dataclass
from enum import StrEnum
from statistics import median
from typing import Any

from .decisions import Phase, PhaseStats


@dataclass(frozen=True)
class Boundary:
    phase: Phase
    request: int
    timestamp: float
    cpu: float | None


def summarize(events: list[Boundary], samples: list[dict[str, Any]]) -> dict[Phase, PhaseStats]:
    result = {}
    for phase in (Phase.LOAD, Phase.PREFILL, Phase.FOLLOW, Phase.DECODE):
        intervals = [(a, b) for a, b in zip(events, events[1:]) if a.phase == phase]
        if not intervals:
            continue
        seconds = sum(b.timestamp - a.timestamp for a, b in intervals)
        cores = None
        durations = [b.cpu - a.cpu for a, b in intervals if a.cpu is not None and b.cpu is not None]
        if seconds > 0 and len(durations) == len(intervals):
            cores = round(sum(durations) / seconds, 2)
        # Do not assign a sample that straddled a boundary to either phase.
        rows = [s for s in samples if s['phase'] == phase]
        result[phase] = phase_stats(rows, cores, round(seconds, 3))
    return result


def phase_stats(rows: list[dict[str, Any]], cores: float | None, seconds: float) -> PhaseStats:
    def flags(key: str) -> int | None:
        known = [r[key] for r in rows if r.get(key) is not None]
        return sum(known) if known else None

    return PhaseStats(
        seconds,
        cores,
        len(rows),
        aggregate(rows, 'busy'),
        aggregate(rows, 'memory_busy'),
        aggregate(rows, 'watts'),
        aggregate(rows, 'clock'),
        aggregate(rows, 'temperature'),
        aggregate(rows, 'rx_mib_s'),
        aggregate(rows, 'tx_mib_s'),
        flags('power_limited'),
        flags('thermal_limited'),
    )


def aggregate(rows: list[dict[str, Any]], key: str) -> float | None:
    values: list[float] = [r[key] for r in rows if r.get(key) is not None]
    if not values:
        return None
    return median(values)


class Hint(StrEnum):
    CAPACITY = 'memory headroom below 1 GiB: test a smaller KV cache'
    SPARSE = 'insufficient phase samples'
    LIMIT = 'clock limit observed: check thermal/power conditions before tuning'
    HYBRID = 'possible CPU/offload wait: compare expert placement or CPU threads'
    MEMORY = 'frequent GPU memory activity: test KV precision; bandwidth not measured'
    UNKNOWN = 'unresolved: compare drafting depth or profile kernel gaps'


def hybrid_signal(stats: PhaseStats | None, cpu_layers: int) -> bool:
    return bool(
        stats
        and stats.samples >= 3
        and stats.busy is not None
        and stats.busy < 75
        and cpu_layers
        and stats.cpu_cores is not None
        and stats.cpu_cores >= 1
    )


def hypothesis(stats: PhaseStats | None, cpu_layers: int, free: int) -> Hint:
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


def live_hint(samples: list[dict[str, Any]], cpu_layers: int) -> str:
    phase = samples[-1]['phase']
    if phase not in (Phase.DECODE, Phase.PREFILL):
        return ''
    rows = [r for r in samples if r['phase'] == phase][-10:]
    stats = phase_stats(
        rows, aggregate(rows, 'cpu_cores'), rows[-1]['elapsed'] - rows[0]['elapsed']
    )
    return f'{phase} · last {len(rows)} samples: {hypothesis(stats, cpu_layers, min(r["free"] for r in rows))}'


def value(number: float | None) -> str:
    return '—' if number is None else f'{number:g}'


def phase_report(stats: dict[str, dict[str, Any]]) -> str:
    lines = [
        'Stage | Total s | CPU cores | GPU % | Mem busy % | W | MHz | °C | PCIe RX/TX MiB/s | Power/heat flags | Samples',
        '---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:',
    ]
    for phase, s in stats.items():
        columns = [
            s['seconds'],
            s['cpu_cores'],
            s['busy'],
            s['memory_busy'],
            s['watts'],
            s['clock'],
            s['temperature'],
        ]
        lines.append(
            ' | '.join(
                [
                    phase,
                    *map(value, columns),
                    f'{value(s["rx_mib_s"])}/{value(s["tx_mib_s"])}',
                    f'{value(s["power_limited"])}/{value(s["thermal_limited"])}',
                    str(s['samples']),
                ]
            )
        )
    return '\n'.join(lines)
