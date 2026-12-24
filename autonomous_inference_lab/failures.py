"""Translate private ledger reasons into public, fixed diagnostics."""

from dataclasses import dataclass
from enum import StrEnum, auto


class FailureCode(StrEnum):
    CANCELLED = auto()
    DEADLINE = auto()
    POWER_CHANGED = auto()
    ON_BATTERY = auto()
    HOST_BUSY = auto()
    GPU_VISIBILITY = auto()
    GPU_ISOLATION = auto()
    MEMORY_GUARD = auto()
    GPU_SAMPLES = auto()
    LOW_ACTIVITY = auto()
    SERVER_LOAD = auto()
    STARTUP_TIMEOUT = auto()
    SHUTDOWN_TIMEOUT = auto()
    ACCOUNTING = auto()
    PROFILER = auto()
    TRACE = auto()
    CONTEXT = auto()
    RETRIEVAL = auto()
    COMPLETION = auto()
    OUTPUT = auto()
    MEASUREMENT = auto()
    OVERHEAD = auto()
    INVALID_PANEL = auto()


@dataclass(frozen=True)
class Failure:
    code: FailureCode
    advice: str


_ADVICE = {
    FailureCode.CANCELLED: 'A stop was requested. Verify that the server shut down.',
    FailureCode.DEADLINE: 'The time budget expired. Verify that the server shut down.',
    FailureCode.POWER_CHANGED: 'Check why the GPU power limit changed during the run.',
    FailureCode.ON_BATTERY: 'Check the external power connection and battery status.',
    FailureCode.HOST_BUSY: 'Check for competing work on the host.',
    FailureCode.GPU_VISIBILITY: 'Check whether the driver reports the server process ID.',
    FailureCode.GPU_ISOLATION: 'Check for other GPU jobs and mismatched process IDs.',
    FailureCode.MEMORY_GUARD: 'Compare GPU memory use and free space with both memory limits.',
    FailureCode.GPU_SAMPLES: 'Check whether GPU monitoring returned usable samples.',
    FailureCode.LOW_ACTIVITY: 'Review GPU activity and model placement in the local measurements.',
    FailureCode.SERVER_LOAD: 'Check the local startup log for build or model incompatibility.',
    FailureCode.STARTUP_TIMEOUT: 'Check the local startup log and server readiness.',
    FailureCode.SHUTDOWN_TIMEOUT: 'The server may still be running. Verify shutdown locally.',
    FailureCode.ACCOUNTING: 'Check the local accounting error. Do not rely on incomplete metrics.',
    FailureCode.PROFILER: 'Check local profiler logs and support for process-level counters.',
    FailureCode.TRACE: 'Review trace coverage and collection errors in the local profiler report.',
    FailureCode.CONTEXT: 'Check the active window, prompt token count and output reserve.',
    FailureCode.RETRIEVAL: 'Review the local retrieval check. Do not use this panel for ranking.',
    FailureCode.COMPLETION: 'Check the local server log for an incomplete response.',
    FailureCode.OUTPUT: 'Check local replies, output lengths and drafting settings.',
    FailureCode.MEASUREMENT: 'Check the panel settings, timings and token counts for consistency.',
    FailureCode.OVERHEAD: 'Check that outputs, counts and cache use match across all three panels.',
    FailureCode.INVALID_PANEL: 'Inspect the local run records for the cause.',
}

_REASONS = {
    'stop requested': FailureCode.CANCELLED,
    'time budget exhausted': FailureCode.DEADLINE,
    'power limit changed': FailureCode.POWER_CHANGED,
    'on battery': FailureCode.ON_BATTERY,
    'host busy; refusing GPU job': FailureCode.HOST_BUSY,
    'ready server not visible to GPU process monitor; cannot verify isolation': (
        FailureCode.GPU_VISIBILITY
    ),
    'other GPU workload or incompatible process identifiers': FailureCode.GPU_ISOLATION,
    'GPU already exceeds configured limits': FailureCode.MEMORY_GUARD,
    'missing GPU samples': FailureCode.GPU_SAMPLES,
    'low GPU activity; inspect measurements': FailureCode.LOW_ACTIVITY,
    'server failed to load': FailureCode.SERVER_LOAD,
    'startup timeout': FailureCode.STARTUP_TIMEOUT,
    'server shutdown timed out': FailureCode.SHUTDOWN_TIMEOUT,
    'profiled server did not drain': FailureCode.SHUTDOWN_TIMEOUT,
    'Nsight server launch failed': FailureCode.PROFILER,
    'perf failed to attach': FailureCode.PROFILER,
    'missing perf counters': FailureCode.PROFILER,
    'CPU counters multiplexed for too much of the request': FailureCode.PROFILER,
    'unsupported profiler clock mapping': FailureCode.TRACE,
    'decode outside trace clock': FailureCode.TRACE,
    'missing GPU kernels or CPU scheduling events': FailureCode.TRACE,
    'trace boundaries do not cover the decode interval': FailureCode.TRACE,
    'lost trace records; inspect local report': FailureCode.TRACE,
    'Nsight reported a collection error; inspect local report': FailureCode.TRACE,
    'wrong active window': FailureCode.CONTEXT,
    'unable to fit exact target': FailureCode.CONTEXT,
    'insufficient output reserve': FailureCode.CONTEXT,
    'server changed prompt length': FailureCode.CONTEXT,
    'retrieval failed': FailureCode.RETRIEVAL,
    'expected uncached three-code retrieval': FailureCode.RETRIEVAL,
    'empty or truncated completion': FailureCode.COMPLETION,
    'interrupted completion': FailureCode.COMPLETION,
    'short answer or suspected refusal': FailureCode.OUTPUT,
    'possible output loop': FailureCode.OUTPUT,
    'incorrect output length or drafting state': FailureCode.OUTPUT,
    'expected a nonnegative integer count': FailureCode.MEASUREMENT,
    'expected a positive finite measurement': FailureCode.MEASUREMENT,
    'missing configuration tag': FailureCode.MEASUREMENT,
    'expected one configuration per ledger': FailureCode.MEASUREMENT,
    'invalid length or truncated response': FailureCode.MEASUREMENT,
    'processed and cached counts do not match input': FailureCode.MEASUREMENT,
    'accepted more tokens than drafted': FailureCode.MEASUREMENT,
    'expected one retrieval and six replies': FailureCode.MEASUREMENT,
    'unmatched input length, retrieval or short generation in panel': FailureCode.MEASUREMENT,
    'empty or incomplete panel': FailureCode.MEASUREMENT,
    'overhead workload changed: output, token counts or cache behavior': FailureCode.OVERHEAD,
    'incomplete overhead panel': FailureCode.OVERHEAD,
    'expected three positive finite rates': FailureCode.OVERHEAD,
    'non-finite overhead estimate': FailureCode.OVERHEAD,
}


def diagnose(reason: str) -> Failure:
    # Old ledger rows may contain arbitrary exception text, including full launch commands.
    if reason.startswith('memory guard:'):
        code = FailureCode.MEMORY_GUARD
    elif reason.startswith('experiment accounting failed'):
        code = FailureCode.ACCOUNTING
    else:
        code = _REASONS.get(reason, FailureCode.INVALID_PANEL)
    return Failure(code, _ADVICE[code])
