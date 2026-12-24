"""One temporary llama.cpp server per panel on a single NVIDIA GPU."""

import json
import os
import secrets
import signal
import socket
import subprocess as sp
import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

from . import host, overhead, profiler, quality
from .decisions import Limits, Metrics, Phase
from .observations import host_summary, observations
from .panel import append, client, measure
from .phases import hypothesis, summarize
from .telemetry import Trace, cpu_seconds, pcie_reader, transfer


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
    fields = ('memory.used,memory.free,utilization.gpu,clocks.sm,power.limit,utilization.memory,'
              'power.draw,temperature.gpu,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_thermal_slowdown,clocks.mem')
    result = sp.check_output(['nvidia-smi', '--query-gpu=' + fields, '--format=csv,noheader,nounits'],
                             timeout=5, text=True)
    used, free, busy, clock, limit, mem, watts, temp, power, heat, memory_clock = map(str.strip, result.strip().split(','))
    flags = {'Active': True, 'Not Active': False}
    return Device(int(used), int(free), int(busy), int(clock), float(limit), optional_number(mem),
                  optional_number(watts), optional_number(temp), flags.get(power), flags.get(heat), optional_number(memory_clock))


def compute_jobs():
    return sp.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                           text=True, timeout=5).split()


def check_server_jobs(pid, *, loading=False):
    jobs = compute_jobs()
    if any(job != str(pid) for job in jobs):
        raise RuntimeError('other GPU workload or incompatible process identifiers')
    if not loading and not jobs:
        raise RuntimeError('ready server not visible to GPU process monitor; cannot verify isolation')


def idle():
    for supply in Path('/sys/class/power_supply').glob('*'):
        if (supply / 'type').read_text().strip() == 'Battery' and (supply / 'status').read_text().strip() == 'Discharging':
            raise RuntimeError('on battery')
    for _ in range(3):
        device = gpu()
        if compute_jobs() or device.busy >= 20 or os.getloadavg()[0] > (os.cpu_count() or 1) * .75:
            raise RuntimeError('host busy; refusing GPU job')
        time.sleep(.4)
    return device


def command(args, config, port, keyfile):
    cmd = [str(args.server), '--host', '127.0.0.1', '--port', str(port), '--api-key-file', keyfile,
           '-m', str(args.model), '-c', str(args.window), '-np', '1', '-ngl', 'all', '-fa', 'on',
           '--jinja', '--no-mmproj', '--no-context-shift', '--no-ui', '--fit', 'off',
           '-ctk', config.key, '-ctv', config.value, '-t', str(config.threads),
           '-b', str(config.batch), '-ub', str(config.ubatch), '--n-cpu-moe', str(config.cpu)]
    if args.engram:
        cmd += ['-lm', 'mmap', '-lzm', 'on', '-ot', 'per_layer_token_embd=CPU']
    if config.depth:
        cmd += ['-md', str(args.draft), '--spec-type', 'draft-mtp', '--spec-draft-n-max', str(config.depth)]
    return cmd


def watch(proc, stop, folder, initial, samples, errors, deadline, trace, limits, diagnostic=False, minimal=False):
    reader = None
    try:
        reader = None if minimal else pcie_reader()
        prior, last = cpu_seconds(proc.pid), time.monotonic()
        previous = None
        while not stop.is_set() and proc.poll() is None:
            next_sample = time.monotonic() + .5
            event = trace.events[-1]
            s = gpu()
            current, now = cpu_seconds(proc.pid), time.monotonic()
            cores = None if prior is None or current is None else round((current-prior)/(now-last), 2)
            prior, last = current, now
            row = dict(elapsed=now, cpu_cores=cores, **asdict(s), rx_mib_s=transfer(reader, 1),
                       tx_mib_s=transfer(reader, 0), request=event.request)
            if not minimal:
                previous, counters = host.sample(proc.pid, previous, diagnostic)
                row.update(counters)
            row['phase'] = event.phase if trace.events[-1] is event else 'transition'
            samples.append(row)
            append(folder / 'gpu.jsonl', row)
            if not limits.allows(s.used, s.free):
                raise RuntimeError(f'memory guard: used {s.used}, free {s.free} MiB')
            if s.limit != initial.limit:
                raise RuntimeError('power limit changed')
            check_stop(folder, deadline)
            check_server_jobs(proc.pid, loading=event.phase == Phase.LOAD)
            stop.wait(max(0, next_sample - time.monotonic()))
    except Exception as exc:
        errors.append(str(exc))
        proc.send_signal(signal.SIGINT)
    finally:
        if reader is not None:
            reader[0].nvmlShutdown()


def activity(samples, initial, cpu_layers):
    if not samples:
        raise RuntimeError('missing GPU samples')
    busy = median(s['busy'] for s in samples)
    if busy < 60:
        # CPU expert execution can leave gaps between GPU kernels even at full clocks.
        if not cpu_layers or busy < max(25, initial.busy + 15) or median(s['clock'] for s in samples) < 1500:
            raise RuntimeError('low GPU activity; inspect measurements')
        print(f'Flag: hybrid GPU utilization {busy}%; inspect before qualification', flush=True)
    return busy


def check_stop(folder, deadline):
    if (folder.parent / 'STOP').exists():
        raise RuntimeError('stop requested')
    if time.monotonic() >= deadline:
        raise RuntimeError('time budget exhausted')


def wait_ready(proc, api, errors):
    for _ in range(180):
        if errors or proc.poll() is not None:
            raise RuntimeError('server failed to load')
        try:
            api('health')
        except OSError:
            time.sleep(1)
            continue
        # Empty process lists can mean unsupported WSL visibility, not exclusive use.
        check_server_jobs(proc.pid)
        return
    raise RuntimeError('startup timeout')


def admission(args, folder, deadline, power):
    initial = idle()
    limits = Limits(args.vram_limit_mib, args.min_free_mib)
    if not limits.allows(initial.used, initial.free):
        raise RuntimeError('GPU already exceeds configured limits')
    if initial.limit != power:
        raise RuntimeError('power limit changed')
    check_stop(folder, deadline)
    return initial, limits


@contextmanager
def guarded_server(args, config, folder, deadline, role, power):
    initial, limits = admission(args, folder, deadline, power)
    samples: list[dict] = []
    errors: list[str] = []
    stop = threading.Event()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(24)
    session = 'lab'+secrets.token_hex(8) if role == 'trace' else None
    with tempfile.NamedTemporaryFile(mode='w') as token, (folder / 'server.log').open('w') as log, ExitStack() as stack:
        token.write(key + '\n')
        token.flush()
        cmd = command(args, config, port, token.name)
        proc = stack.enter_context(profiler.launched(cmd, folder, log, session))
        trace = Trace(proc.pid)
        trace.mark(Phase.LOAD)
        monitor = threading.Thread(target=watch, args=(proc, stop, folder, initial, samples, errors, deadline, trace, limits,
                                                       role == 'diagnostic', role == 'baseline'))
        try:
            monitor.start()
            api = client(port, key, trace)
            wait_ready(proc, api, errors)
            trace.mark(Phase.PREPARE)
            if session:
                api = profiler.capture(api, session, folder, proc, log)
            yield api, trace, samples, initial
        finally:
            stop.set()
            if monitor.ident is not None:
                monitor.join()
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=120)
            trace.mark(Phase.DONE)
            trace.save(folder)
            if errors:
                raise RuntimeError(errors[0])


def run_panel(args, config, target, folder, deadline, role, *, power):
    with guarded_server(args, config, folder, deadline, role, power) as (api, trace, samples, initial):
        if role == 'quality':
            return quality.check(api, args.window, target, folder, trace)
        start = len(samples)
        start_cost = overhead.reading()
        numbers = measure(api, target, args.window, folder, config.depth)
        # Sample before wait(): reaping llama-server would charge its CPU to the helpers.
        overhead.save_cost(folder, start_cost, overhead.reading())
    busy = activity(samples[start:], initial, config.cpu)
    phases = summarize(trace.events, samples)
    free = min(s['free'] for s in samples)
    print(hypothesis(phases.get(Phase.DECODE), config.cpu, free), flush=True)
    rows = [json.loads(line) for line in (folder/'requests.jsonl').read_text().splitlines()]
    extra = observations(rows, [asdict(event) for event in trace.events], samples)
    deep = profiler.analyze(folder, trace) if role == 'trace' else None
    decode, prefill, follow = numbers
    return Metrics(decode, prefill, follow, free, max(s['used'] for s in samples), busy,
                   phases, extra, host_summary(samples), deep)
