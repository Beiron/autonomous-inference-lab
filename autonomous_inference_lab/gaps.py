"""Summarize process-scoped Nsight Systems SQLite events in the client decode window."""

import sqlite3
from bisect import bisect_right
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from heapq import merge
from typing import NamedTuple


class Op(NamedTuple):
    start: int
    end: int
    kind: str
    submission: int | None


@dataclass(frozen=True)
class Window:
    start: int
    end: int

    @property
    def length(self):
        return self.end - self.start


def decode_window(db, events, request):
    mapping = db.execute("""SELECT a.clockName,b.clockName,t.rateRatio,t.sourceTimestamp,t.targetTimestamp
        FROM TIME_SYNCHRONIZATION t JOIN TIME_DOMAIN a ON t.sourceTimeDomainUuid=a.timeDomainUuid
        JOIN TIME_DOMAIN b ON t.targetTimeDomainUuid=b.timeDomainUuid""").fetchall()
    (origin,) = db.execute('SELECT systemClockNs FROM TARGET_INFO_SESSION_START_TIME').fetchone()
    if ('PosixMonotonic', 'SyncNs', 1, 0, 0) not in mapping or (
        'SyncNs',
        'SessionNs',
        1,
        origin,
        0,
    ) not in mapping:
        raise ValueError('unsupported profiler clock mapping')
    start, end = [
        round(e.timestamp * 1e9) - origin
        for e in events
        if e.request == request and e.phase in ('decode', 'between-requests')
    ]
    if not 0 <= start < end:
        raise ValueError('decode outside trace clock')
    return Window(start, end)


def cpu_intervals(db, pid, window):
    # Scheduling intervals measure running threads, including spin waits, not useful CPU work.
    active = {}
    for t, entered, tid in db.execute(
        """SELECT start,isSchedIn,globalTid FROM SCHED_EVENTS
            WHERE (globalTid >> 24)=? AND start < ? ORDER BY start""",
        (pid >> 24, window.end),
    ):
        if entered:
            active[tid] = t
        elif tid in active:
            start = max(active.pop(tid), window.start)
            if t > start:
                yield start, t
    for start in active.values():
        yield max(start, window.start), window.end


def operations(db, pid, device, w, tables):
    # A CUDA graph launch can produce many GPU activities. Join its entry timestamp, not its duration.
    submitted = dict(
        db.execute(
            """SELECT correlationId,min(start) FROM CUPTI_ACTIVITY_KIND_RUNTIME
                                  WHERE globalTid >> 24 = ? GROUP BY correlationId""",
            (pid >> 24,),
        )
    )
    names = dict(db.execute('SELECT id,value FROM StringIds'))
    copies = {1: 'H→D', 2: 'D→H', 8: 'D→D'}
    streams = []
    for kind, field in [('KERNEL', 'shortName'), ('MEMCPY', 'copyKind'), ('MEMSET', '0')]:
        table = 'CUPTI_ACTIVITY_KIND_' + kind
        if table not in tables:
            continue
        sql = f"""SELECT start,end,{field},correlationId FROM {table} WHERE globalPid=? AND deviceId=?
                  AND end>? AND start<? ORDER BY start"""

        def read(cursor, category):
            for start, end, idx, corr in cursor:
                label = names[idx] if category == 'KERNEL' else copies.get(idx, category)
                yield Op(max(start, w.start), min(end, w.end), label, submitted.get(corr))

        streams.append(read(db.execute(sql, (pid, device, w.start, w.end)), kind))
    return merge(*streams, key=lambda op: op.start)


def bins_add(bins, w, start, end):
    scale = len(bins) / w.length
    lo, hi = (start - w.start) * scale, (end - w.start) * scale
    for i in range(int(lo), min(len(bins), int(hi) + 1)):
        bins[i] += max(0, min(i + 1, hi) - max(i, lo))


def cpu_samples(db, pid, w):
    sql = """SELECT c.start,s.value,m.value FROM COMPOSITE_EVENTS c
        JOIN SAMPLING_CALLCHAINS a ON a.id=c.id AND a.stackDepth=0
        LEFT JOIN StringIds s ON s.id=a.symbol LEFT JOIN StringIds m ON m.id=a.module
        WHERE c.globalTid >> 24 = ? AND c.start>=? AND c.start<?"""
    for t, symbol, module in db.execute(sql, (pid >> 24, w.start, w.end)):
        if (symbol or '').startswith('ggml_vec_dot_'):
            label = 'GGML dot products'
        elif '/libgomp.' in (module or ''):
            label = 'OpenMP runtime'
        elif '/libcuda.' in (module or ''):
            label = 'CUDA driver'
        else:
            label = 'Other or unknown'
        yield t, label


def sample_groups(samples, ranges):
    starts = [a for a, _ in ranges]
    inside, outside = Counter[str](), Counter[str]()
    for t, label in samples:
        i = bisect_right(starts, t) - 1
        bucket = inside if i >= 0 and t < ranges[i][1] else outside
        bucket[label] += 1
    return {'inside': dict(inside), 'outside': dict(outside)}


def gap_summary(largest, duration, groups):
    return dict(
        large_count=sum(groups.values()),
        large_ms=sum(duration.values()) / 1e6,
        pairs=[
            dict(before=k[0], after=k[1], submission=k[2], count=groups[k], ms=v / 1e6)
            for k, v in duration.most_common(8)
        ],
        gaps=[
            dict(start_ms=t / 1e6, ms=g / 1e6, before=b, after=a, submission=s)
            for g, t, b, a, s in sorted(largest, reverse=True)[:12]
        ],
    )


def submission_state(previous, op):
    if op.submission is None:
        return 'unknown'
    return 'late' if op.submission > previous.end else 'earlier'


def analyze(ops, cpu, w, samples=()):
    gpu_bins, cpu_bins = [0.0] * 120, [0.0] * 120
    for start, end in cpu:
        bins_add(cpu_bins, w, start, end)
    groups, duration = Counter[tuple[str, str, str]](), Counter[tuple[str, str, str]]()
    kernels, roundtrips = Counter[str](), []
    previous, first, covered, total, largest = None, None, 0, 0, []
    for op in ops:
        if op.end <= op.start:
            continue
        if op.kind not in ('H→D', 'D→H', 'D→D', 'MEMSET', 'MEMCPY'):
            kernels[op.kind] += op.end - op.start
        if previous is None:
            first = op.start
        elif op.end <= previous.end:
            continue
        elif op.start > previous.end:
            gap = op.start - previous.end
            total += gap
            if gap > 100_000:
                key = (previous.kind, op.kind, submission_state(previous, op))
                if key == ('D→H', 'H→D', 'late'):
                    roundtrips.append((previous.end, op.start))
                groups[key] += 1
                duration[key] += gap
                largest.append((gap, previous.end - w.start, *key))
        left = max(previous.end, op.start) if previous else op.start
        bins_add(gpu_bins, w, left, op.end)
        covered += op.end - left
        previous = op
    if not previous or not kernels or not any(cpu_bins):
        raise ValueError('missing GPU kernels or CPU scheduling events')
    boundary = first - w.start + w.end - previous.end
    if boundary > w.length * 0.05 or covered + total + boundary != w.length:
        raise ValueError('trace boundaries do not cover the decode interval')
    summary = trace_summary(w, covered, total, boundary, kernels, gpu_bins, cpu_bins)
    summary['cpu_samples'] = sample_groups(samples, roundtrips)
    return summary | gap_summary(largest, duration, groups)


def trace_summary(w, covered, total, boundary, kernels, gpu_bins, cpu_bins):
    return dict(
        duration_ms=w.length / 1e6,
        covered_ms=covered / 1e6,
        gap_ms=total / 1e6,
        boundary_ms=boundary / 1e6,
        kernels=[dict(name=k, ms=v / 1e6) for k, v in kernels.most_common(6)],
        gpu_pct=[round(100 * x, 2) for x in gpu_bins],
        cpu_cores=[round(x, 3) for x in cpu_bins],
    )


def extract(path, events, request, target_pid):
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        w = decode_window(db, events, request)
        ((pid, device),) = db.execute(
            """SELECT DISTINCT globalPid,deviceId FROM CUPTI_ACTIVITY_KIND_KERNEL
                                    WHERE (globalPid >> 24) & 16777215 = ?""",
            (target_pid,),
        ).fetchall()
        issues = Counter[str]()
        if 'DIAGNOSTIC_EVENT' in tables:
            for level, text in db.execute(
                'SELECT severity,text FROM DIAGNOSTIC_EVENT WHERE severity IN (2,3)'
            ):
                if 'dropped' in text.lower() or 'lost events' in text.lower():
                    raise ValueError('lost trace records; inspect local report')
                if level == 3 and not text.startswith(('GetGraphId(', 'GetGraphNodeId(')):
                    raise ValueError('Nsight reported a collection error; inspect local report')
                issues['graph_id_errors' if level == 3 else 'warnings'] += 1
        summary = analyze(
            operations(db, pid, device, w, tables),
            cpu_intervals(db, pid, w),
            w,
            cpu_samples(db, pid, w),
        )
        summary['issues'] = dict(issues)
        return summary
