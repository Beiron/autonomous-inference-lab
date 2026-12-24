"""Pure benchmark comparisons and memory admission. No hardware or filesystem access."""

import math
from dataclasses import dataclass, field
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
    SHUTDOWN = 'shutdown'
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
class PanelAudit:
    valid: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    requests: int
    input_tokens: int | None
    cached_tokens: int | None
    processed_tokens: int | None
    retrieval_tokens: int | None
    reply_tokens: int | None
    decode_tokens: int | None
    gpu_samples: int
    transition_samples: int
    decode_samples: int
    sampled_replies: int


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
    audit: PanelAudit | None = None


class Verdict(StrEnum):
    INVALID = 'invalid measurement; inconclusive'
    LIMITED = 'clock limit during decode; inconclusive'
    NO_GAIN = 'no clear decode gain'
    PREFILL = 'prefill regression'
    FOLLOW_UP = 'follow-up regression'
    HEADROOM = 'less memory headroom'
    WIN = 'provisional improvement'


@dataclass(frozen=True)
class Comparison:
    tested: Settings
    reason: Verdict
    incumbent: Settings


@dataclass(frozen=True)
class RunResult:
    incumbent: Settings
    smoke_passed: bool | None = None
    qualified: bool = field(default=False, init=False)


def verdict(before: Metrics, trial: Metrics, after: Metrics) -> Verdict:
    for run in (before, trial, after):
        values = (run.decode, run.prefill, run.follow_ms, run.min_free)
        if any(not math.isfinite(value) or value <= 0 for value in values):
            return Verdict.INVALID
        decode = (run.phases or {}).get(Phase.DECODE)
        if decode and (decode.thermal_limited or decode.power_limited):
            return Verdict.LIMITED
    if trial.decode <= max(before.decode, after.decode) * 1.03:
        return Verdict.NO_GAIN
    if trial.prefill < max(before.prefill, after.prefill) * 0.97:
        return Verdict.PREFILL
    if trial.follow_ms > min(before.follow_ms, after.follow_ms) * 1.03:
        return Verdict.FOLLOW_UP
    if trial.min_free < min(1024, min(before.min_free, after.min_free) * 0.97):
        return Verdict.HEADROOM
    return Verdict.WIN
