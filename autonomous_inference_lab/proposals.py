"""Choose experiments from supplied measurements, resource limits and CPU capacity."""

from collections.abc import Iterator
from dataclasses import replace
from typing import Any

from .decisions import Limits, Metrics, Phase, Settings
from .phases import Hint, hypothesis


def fits(control: Metrics, layer_mib: int, limits: Limits) -> bool:
    # Maintain the usual admission threshold and allow for desktop memory drift.
    return control.min_free >= 1200 and limits.allows(
        control.peak_used, control.min_free, layer_mib + 128
    )


def candidates(base: Settings, free: int, growth_ok: bool) -> Iterator[Settings]:
    # One change from the incumbent; avoid approaching the guard for a speed gain.
    if growth_ok and base.cpu and free >= 1200:
        yield replace(base, cpu=base.cpu - 1)
    if base.depth and (growth_ok or base.depth > 1):
        yield replace(base, depth=1 if base.depth == 2 else 2)
    if base.value == 'q8_0':
        yield replace(base, value='q4_0')
    if base.depth:
        for depth in (3, 0, 4):
            if depth != base.depth and (growth_ok or depth < base.depth):
                yield replace(base, depth=depth)
    if growth_ok and base.ubatch < base.batch and free >= 1024:
        yield replace(base, ubatch=min(base.batch, base.ubatch * 2))
    if base.threads > 2:
        yield replace(base, threads=base.threads - 2)


def trace_candidate(
    base: Settings, free: int, deep: dict[str, Any] | None, growth_ok: bool, cpu_count: int
) -> Settings | None:
    # Frequent round trips suggest a placement test, not a diagnosis of CPU stalls.
    if not deep or not deep['large_ms'] or not base.cpu:
        return None
    ms = sum(
        p['ms']
        for p in deep['pairs']
        if p['before'] == 'D→H' and p['after'] == 'H→D' and p['submission'] == 'late'
    )
    if ms < deep['large_ms'] / 2:
        return None
    if growth_ok and free >= 1200:
        return replace(base, cpu=base.cpu - 1)
    if base.threads + 2 <= cpu_count:
        return replace(base, threads=base.threads + 2)
    return None


def prioritized(
    base: Settings,
    control: Metrics,
    limits: Limits,
    cpu_count: int,
    deep: dict[str, Any] | None = None,
) -> Iterator[Settings]:
    phases = control.phases or {}
    hint = hypothesis(phases.get(Phase.DECODE), base.cpu, control.min_free)
    if hint == Hint.LIMIT:
        return
    # Screen against measured variation, not an estimate of the new allocation.
    growth_ok = limits.allows(control.peak_used, control.min_free, extra=128)
    if experiment := trace_candidate(base, control.min_free, deep, growth_ok, cpu_count):
        yield experiment
    if hint == Hint.HYBRID and base.threads > 2:
        yield replace(base, threads=base.threads - 2)
    if hint in (Hint.CAPACITY, Hint.MEMORY) and base.value == 'q8_0':
        yield replace(base, value='q4_0')
    yield from candidates(base, control.min_free, growth_ok)
