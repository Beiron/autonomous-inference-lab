"""Local phase boundaries and sampled counters; no prompt or credential capture."""

import ctypes as ct
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .host import Host
from .phases import Boundary


@dataclass
class ProbeState:
    cpu: float | None
    timestamp: float
    host: Host | None = None


def cpu_seconds(pid):
    # /proc stat starts with PID and a parenthesized name which can include spaces.
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf('SC_CLK_TCK')
    except (OSError, IndexError, ValueError):
        return None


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
