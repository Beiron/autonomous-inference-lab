"""Pure benchmark comparisons and memory admission. No hardware or filesystem access."""

import math
from dataclasses import dataclass
from enum import StrEnum


@dataclass(frozen=True)
class Settings:
    cpu: int
    depth: int
    key: str = 'q8_0'
    value: str = 'q8_0'
    threads: int = 8
    batch: int = 2048
    ubatch: int = 512


@dataclass(frozen=True)
class Limits:
    used_mib: int
    free_mib: int

    def allows(self, used: int, free: int, extra: int = 0) -> bool:
        return used + extra <= self.used_mib and free - extra >= self.free_mib


class Phase(StrEnum):
    LOAD = 'load'
    PREPARE = 'prepare'
    WARMUP = 'warmup'
    PREFILL = 'uncached-prefill'
    RETRIEVAL = 'retrieval'
    FOLLOW = 'follow-up-prefill'
    DECODE = 'decode'
    GAP = 'between-requests'
    QUALITY = 'quality'
    DONE = 'done'


@dataclass(frozen=True)
class PhaseStats:
    seconds: float
    cpu_cores: float | None
    samples: int
    busy: float | None
    memory_busy: float | None
    watts: float | None
    clock: float | None
    temperature: float | None
    rx_mib_s: float | None
    tx_mib_s: float | None
    power_limited: int | None
    thermal_limited: int | None


@dataclass(frozen=True)
class Metrics:
    decode: float
    prefill: float
    follow_ms: float
    min_free: int
    peak_used: int
    gpu_busy: float
    phases: dict[Phase, PhaseStats] | None = None
    observations: dict[str, object] | None = None
    host: dict[str, object] | None = None
    deep: dict[str, object] | None = None


def verdict(before: Metrics, trial: Metrics, after: Metrics) -> str:
    for run in (before, trial, after):
        values = (run.decode, run.prefill, run.follow_ms, run.min_free)
        if any(not math.isfinite(value) or value <= 0 for value in values):
            return 'invalid measurement; inconclusive'
        decode = (run.phases or {}).get(Phase.DECODE)
        if decode and (decode.thermal_limited or decode.power_limited):
            return 'clock limit during decode; inconclusive'
    if trial.decode <= max(before.decode, after.decode) * 1.03:
        return 'no clear decode gain'
    if trial.prefill < max(before.prefill, after.prefill) * .97:
        return 'prefill regression'
    if trial.follow_ms > min(before.follow_ms, after.follow_ms) * 1.03:
        return 'follow-up regression'
    if trial.min_free < min(1024, min(before.min_free, after.min_free) * .97):
        return 'less memory headroom'
    return 'provisional improvement'
