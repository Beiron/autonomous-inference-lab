"""Derive read-only metrics from completed samples, including older ledgers."""

from math import ceil
from statistics import median


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[ceil(len(ordered) * fraction) - 1] if ordered else None


def gpu_energy(events, samples):
    # Integrate device power between samples, clipping each interval to timed decode.
    spans = [
        (a['timestamp'], b['timestamp'])
        for a, b in zip(events, events[1:])
        if a['phase'] == 'decode'
    ]
    duration = sum(end - start for start, end in spans)
    joules = covered = 0
    for a, b in zip(samples, samples[1:]):
        if a.get('watts') is None or b.get('watts') is None:
            continue
        left, right = a['elapsed'], b['elapsed']
        if not 0 < right - left <= 1.5:
            continue
        for start, end in spans:
            dt = min(right, end) - max(left, start)
            if dt > 0:
                covered += dt
                joules += dt * (a['watts'] + b['watts']) / 2
    if duration and covered >= duration * 0.95:
        return joules * duration / covered
    return None


def observations(rows, events, samples):
    if not rows:
        return {}
    probe, replies = rows[0], rows[1:]
    result = dict(uncached_s=probe['ttft'], codes=probe.get('found'), replies=len(replies))
    if not replies:
        return result
    gaps = [v for r in replies for v in r.get('gaps_ms', [])]
    result['evidence'] = decode_evidence(samples)
    result.update(
        reuse_pct=100 * sum(r['cached'] for r in replies) / sum(r['input'] for r in replies),
        tokens=sum(r['n'] for r in replies),
        chunk_count=len(gaps),
        tps_low=min(r['wall_tps'] for r in replies),
        tps_high=max(r['wall_tps'] for r in replies),
        new_tokens=median(r['processed'] for r in replies),
    )
    for p in (50, 95, 99):
        result[f'gap_p{p}'] = percentile(gaps, p / 100)
    if all(r.get('draft') is not None and r.get('accepted') is not None for r in replies):
        drafts = sum(r['draft'] for r in replies)
        if drafts:
            result.update(draft_pct=100 * sum(r['accepted'] for r in replies) / drafts)
    if len(replies) == 6 and sum(e['phase'] == 'decode' for e in events) == 6:
        energy = gpu_energy(events, samples)
        tokens = sum(r['n'] - 1 for r in replies)
        if energy is not None and tokens > 0:
            result.update(gpu_joules=energy, gpu_j_per_token=energy / tokens)
    return result


def decode_evidence(samples):
    rows = [s for s in samples if s.get('phase') == 'decode' and 'host_probe_ms' in s]
    if len(rows) < 3:
        return []
    notes = []
    valid = [
        s for s in rows if s.get('read_mib_s') is not None and s.get('major_faults_s') is not None
    ]
    if len(valid) >= 3:
        read = median(s['read_mib_s'] for s in valid)
        faults = median(s['major_faults_s'] for s in valid)
        if read > 0 and faults > 0:
            notes.append(
                f'Decode medians: {faults:.1f} major faults/s, {read:.2f} MiB/s read. '
                'Repeat with warm files before attributing a slowdown to storage.'
            )
        elif all(s['read_mib_s'] == s['major_faults_s'] == 0 for s in valid):
            notes.append('No process reads or major faults in sampled decode intervals.')
        else:
            notes.append(f'Decode medians: {faults:.1f} major faults/s, {read:.2f} MiB/s read.')
    waits = [s['sched_wait_ms_s'] for s in rows if s.get('sched_wait_ms_s') is not None]
    if len(waits) >= 3:
        notes.append(
            f'Decode run queue: {median(waits):.2f} thread-ms/s median, '
            f'{max(waits):.2f} peak. This excludes time blocked on synchronization.'
        )
    return notes


def host_summary(samples):
    result = {}
    for key in (
        'rss_mib',
        'major_faults_s',
        'minor_faults_s',
        'read_mib_s',
        'write_mib_s',
        'sched_wait_ms_s',
        'switches_s',
        'host_probe_ms',
    ):
        values = [s[key] for s in samples if s.get(key) is not None]
        if values:
            result[key] = max(values) if key != 'host_probe_ms' else median(values)
    return result
