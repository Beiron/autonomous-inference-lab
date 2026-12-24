"""Measure mean child CPU time and wall latency per watchdog query, not inference slowdown."""

import argparse
import json
import resource
import subprocess as sp
import time
from dataclasses import asdict, dataclass

# Mirror server.watch without importing the runner or parsing device data.
QUERIES = (
    (
        'gpu',
        '--query-gpu=memory.used,memory.free,utilization.gpu,clocks.sm,power.limit,utilization.memory,'
        'power.draw,temperature.gpu,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_thermal_slowdown,clocks.mem',
        '--format=csv,noheader,nounits',
    ),
    ('processes', '--query-compute-apps=pid', '--format=csv,noheader'),
)


@dataclass
class Cost:
    child_cpu_ms: float = 0.0
    wall_ms: float = 0.0


def child_cpu() -> float:
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--execute', action='store_true', help='run both nvidia-smi queries')
    parser.add_argument(
        '--repetitions', type=int, default=10, help='pairs of queries (1–100, default 10)'
    )
    args = parser.parse_args()
    count = args.repetitions
    if not 1 <= count <= 100:
        parser.error('repetitions must be between 1 and 100')
    if not args.execute:
        print(f'Would run {count} pairs of nvidia-smi queries. Add --execute to measure.')
        return

    totals = {name: Cost() for name, _, _ in QUERIES}
    for _ in range(count):
        for name, query, fmt in QUERIES:
            cpu = child_cpu()
            start = time.perf_counter()
            try:
                sp.check_output(['nvidia-smi', query, fmt], stderr=sp.DEVNULL, timeout=5)
            except (OSError, sp.SubprocessError):
                parser.exit(1, f'nvidia-smi {name} query failed or timed out\n')
            totals[name].wall_ms += (time.perf_counter() - start) * 1000
            totals[name].child_cpu_ms += (child_cpu() - cpu) * 1000
    means = {
        name: asdict(Cost(cost.child_cpu_ms / count, cost.wall_ms / count))
        for name, cost in totals.items()
    }
    print(json.dumps({'repetitions': count, 'mean_per_query': means}))


if __name__ == '__main__':
    main()
