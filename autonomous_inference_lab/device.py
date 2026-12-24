"""Read device counters and verify the host is ready for one local workload."""

import os
import subprocess as sp
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Device:
    used: int
    free: int
    busy: int
    clock: int
    limit: float
    memory_busy: float | None = None
    watts: float | None = None
    temperature: float | None = None
    power_limited: bool | None = None
    thermal_limited: bool | None = None
    memory_clock: float | None = None


def optional_number(text):
    try:
        return float(text)
    except ValueError:
        return None


def gpu():
    fields = (
        'memory.used,memory.free,utilization.gpu,clocks.sm,power.limit,utilization.memory,'
        'power.draw,temperature.gpu,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_thermal_slowdown,clocks.mem'
    )
    result = sp.check_output(
        ['nvidia-smi', '--query-gpu=' + fields, '--format=csv,noheader,nounits'],
        timeout=5,
        text=True,
    )
    used, free, busy, clock, limit, mem, watts, temp, power, heat, memory_clock = map(
        str.strip, result.strip().split(',')
    )
    flags = {'Active': True, 'Not Active': False}
    return Device(
        int(used),
        int(free),
        int(busy),
        int(clock),
        float(limit),
        optional_number(mem),
        optional_number(watts),
        optional_number(temp),
        flags.get(power),
        flags.get(heat),
        optional_number(memory_clock),
    )


def compute_jobs():
    return sp.check_output(
        ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True, timeout=5
    ).split()


def check_server_jobs(pid, *, loading=False):
    jobs = compute_jobs()
    if any(job != str(pid) for job in jobs):
        raise RuntimeError('other GPU workload or incompatible process identifiers')
    if not loading and not jobs:
        raise RuntimeError(
            'ready server not visible to GPU process monitor; cannot verify isolation'
        )


def idle():
    for supply in Path('/sys/class/power_supply').glob('*'):
        if (supply / 'type').read_text().strip() == 'Battery' and (
            supply / 'status'
        ).read_text().strip() == 'Discharging':
            raise RuntimeError('on battery')
    for _ in range(3):
        device = gpu()
        if compute_jobs() or device.busy >= 20 or os.getloadavg()[0] > (os.cpu_count() or 1) * 0.75:
            raise RuntimeError('host busy; refusing GPU job')
        time.sleep(0.4)
    return device
