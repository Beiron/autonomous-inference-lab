"""Measure the client and completed helpers while the inference process is still alive."""

import json
import math
import resource
import time
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Reading:
    wall: float
    cpu: float
    helpers: float
    rss_kib: int
    written: int


def reading() -> Reading:
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    io = dict(line.split(': ') for line in Path('/proc/self/io').read_text().splitlines())
    return Reading(
        time.monotonic(),
        time.process_time(),
        children.ru_utime + children.ru_stime,
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        int(io['write_bytes']),
    )


def save_cost(folder: Path, start: Reading, end: Reading) -> None:
    delta = Reading(
        end.wall - start.wall,
        end.cpu - start.cpu,
        end.helpers - start.helpers,
        end.rss_kib,
        end.written - start.written,
    )
    (folder / 'runner.json').write_text(json.dumps(asdict(delta)) + '\n')


def workload(panel: Path) -> list[tuple[object, ...]]:
    fields = ('text', 'input', 'cached', 'processed', 'n', 'draft', 'accepted')
    with (panel / 'panel.jsonl').open() as stream:
        rows = [tuple(row[k] for k in fields) for row in map(json.loads, stream)]
    if len(rows) != 7:
        raise ValueError('incomplete overhead panel')
    return rows


def slowdown(rates: list[float], reverse: bool) -> float:
    if len(rates) != 3 or any(
        type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in rates
    ):
        raise ValueError('expected three positive finite rates')
    before, middle, after = rates
    midpoint = (before + after) / 2
    monitored, baseline = (midpoint, middle) if reverse else (middle, midpoint)
    loss = 1 - monitored / baseline
    if not math.isfinite(midpoint) or not math.isfinite(loss):
        raise ValueError('non-finite overhead estimate')
    return loss


def comparison(rates: list[float], reverse: bool = False) -> str:
    loss = slowdown(rates, reverse)
    before, _, after = rates
    spread = abs(before - after) / ((before + after) / 2)
    outer = 'Monitored' if reverse else 'Baseline'
    return (
        f'Monitored decode vs. baseline: {-loss:+.2%}. '
        f'{outer} spread: {spread:.2%}. One comparison cannot establish a sub-1% effect.'
    )


def cost_line(folder: Path) -> str:
    cost = Reading(**json.loads((folder / 'runner.json').read_text()))
    return (
        f'- {folder.name}: {cost.wall:.2f} s elapsed; runner {cost.cpu:.3f} CPU s; '
        f'completed helpers {cost.helpers:.3f} CPU s; {(cost.cpu + cost.helpers) / cost.wall:.2%} of one core; '
        f'runner peak so far {cost.rss_kib / 1024:.1f} MiB; '
        f'runner writes {cost.written / 1024:.0f} KiB.'
    )
