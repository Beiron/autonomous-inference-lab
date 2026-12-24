"""Check completed timed panels without retaining request or device details."""

from collections.abc import Mapping, Sequence
from math import isfinite
from typing import Any, TypeGuard

from .decisions import PanelAudit, Phase

Row = Mapping[str, Any]
REPLIES = 6
OUTPUT = 256
RETRIEVAL_LIMIT = 64
INPUT_TOLERANCE = 24  # Same tail-length allowance as inference_panel.panel_line.


def _count(value: object) -> TypeGuard[int]:
    return type(value) is int and value >= 0


def _finite(value: object) -> TypeGuard[float]:
    return type(value) is int or (type(value) is float and isfinite(value))


def _stream_valid(row: Row) -> bool:
    for key in ('ttft', 'tps', 'wall_tps'):
        value = row.get(key)
        if key == 'wall_tps' and row.get('n') == 1 and _finite(value) and value == 0:
            continue
        if not _finite(value) or value <= 0:
            return False
    gaps = row.get('gaps_ms')
    # One content chunk can contain the whole reply. Gaps are not token intervals.
    if not isinstance(gaps, list) or not all(_finite(g) and g >= 0 for g in gaps):
        return False
    for key in ('prompt_ms', 'decode_ms'):
        value = row.get(key)
        if value is not None and (not _finite(value) or value < 0):
            return False
    return True


def _request_errors(rows: Sequence[Row], target: int) -> set[str]:
    if len(rows) != REPLIES + 1:
        return {'request_count'}
    if not all(isinstance(row, Mapping) for row in rows):
        return {'request_shape'}
    errors = set[str]()
    tag = rows[0].get('tag')
    for index, row in enumerate(rows):
        if not isinstance(tag, str) or not tag.strip() or row.get('tag') != tag:
            errors.add('configuration')
        if row.get('truncated') or not _stream_valid(row):
            errors.add('stream')
        draft, accepted = row.get('draft'), row.get('accepted')
        if draft is not None or accepted is not None:
            if not (_count(draft) and _count(accepted)) or accepted > draft:
                errors.add('draft_counts')
        if not all(_count(row.get(k)) for k in ('input', 'cached', 'processed', 'n')):
            errors.add('token_counts')
            continue
        if not row['processed'] or row['cached'] + row['processed'] != row['input']:
            errors.add('input_balance')
        if index == 0:
            if (
                not _count(target)
                or row['input'] != target
                or row['cached']
                or not _count(row.get('found'))
                or row['found'] != 3
                or not 0 < row['n'] <= RETRIEVAL_LIMIT
            ):
                errors.add('retrieval')
        elif (
            'found' in row
            or not row['cached']
            or row['n'] != OUTPUT
            or not _count(target)
            or abs(row['input'] - target) > INPUT_TOLERANCE
        ):
            errors.add('follow_up')
    return errors


def _timeline(events: Sequence[Row]) -> list[tuple[Phase, int, float]]:
    expected = [
        (Phase.LOAD, 0),
        (Phase.PREPARE, 0),
        (Phase.WARMUP, -1),
        (Phase.GAP, -1),
        (Phase.PREFILL, 0),
        (Phase.RETRIEVAL, 0),
        (Phase.GAP, 0),
    ]
    for index in range(1, REPLIES + 1):
        expected.extend([(Phase.FOLLOW, index), (Phase.DECODE, index), (Phase.GAP, index)])
    expected.append((Phase.DONE, 0))
    if len(events) != len(expected):
        return []
    timeline: list[tuple[Phase, int, float]] = []
    for event, (phase, request) in zip(events, expected):
        if not isinstance(event, Mapping) or event.get('phase') != phase:
            return []
        if type(event.get('request')) is not int or event['request'] != request:
            return []
        stamp = event.get('timestamp')
        if stamp is None or not _finite(stamp) or (timeline and stamp <= timeline[-1][2]):
            return []
        timeline.append((phase, request, stamp))
    return timeline


def _sample_matches(sample: Row, phase: Phase, request: int) -> bool:
    index = sample.get('request')
    return sample.get('phase') == phase and type(index) is int and index == request


def _coverage(
    samples: Sequence[Row], timeline: list[tuple[Phase, int, float]]
) -> tuple[int, int, int, list[str]]:
    warnings = []
    transitions = bad = 0
    decoded = []
    previous = None
    interval = 0
    for sample in samples:
        if not isinstance(sample, Mapping):
            bad += 1
            continue
        stamp = sample.get('elapsed')
        if not _finite(stamp) or (previous is not None and stamp <= previous):
            bad += 1
            continue
        previous = stamp
        if not timeline:
            continue
        if not timeline[0][2] <= stamp < timeline[-1][2]:
            bad += 1
            continue
        if sample.get('phase') == 'transition':
            transitions += 1
            continue
        while timeline[interval + 1][2] <= stamp:
            interval += 1
        phase, request, _ = timeline[interval]
        if not _sample_matches(sample, phase, request):
            bad += 1
        elif phase == Phase.DECODE:
            decoded.append(request)
    if bad:
        warnings.append('unreliable_samples')
    if not samples:
        warnings.append('no_gpu_samples')
    covered = len(set(decoded))
    if covered < REPLIES:
        warnings.append('incomplete_decode_coverage')
    return transitions, len(decoded), covered, warnings


def _outage(samples: Sequence[Row], timeline: list[tuple[Phase, int, float]]) -> bool:
    # Apply the energy estimator's 1.5 s gap limit within each decode, including both edges.
    for (phase, request, start), (_, _, end) in zip(timeline, timeline[1:]):
        if phase != Phase.DECODE or end - start <= 1.5:
            continue
        last = start
        for sample in samples:
            if not isinstance(sample, Mapping) or not _sample_matches(sample, phase, request):
                continue
            stamp = sample.get('elapsed')
            if not _finite(stamp) or not last < stamp < end:
                continue
            if stamp - last > 1.5:
                return True
            last = stamp
        if end - last > 1.5:
            return True
    return False


def audit_panel(
    rows: Sequence[Row], events: Sequence[Row], samples: Sequence[Row], target: int
) -> PanelAudit:
    """Count all prompts, but only follow-up tokens after first content for decode."""
    errors = _request_errors(rows, target)
    complete = not errors
    timeline = _timeline(events)
    if not timeline:
        errors.add('phase_sequence')
    elif _outage(samples, timeline):
        errors.add('decode_sampling_outage')
    transitions, decoded, covered, warnings = _coverage(samples, timeline)
    replies = sum(row['n'] for row in rows[1:]) if complete else None
    return PanelAudit(
        valid=not errors,
        errors=tuple(sorted(errors)),
        warnings=tuple(warnings),
        requests=len(rows),
        input_tokens=sum(r['input'] for r in rows) if complete else None,
        cached_tokens=sum(r['cached'] for r in rows) if complete else None,
        processed_tokens=sum(r['processed'] for r in rows) if complete else None,
        retrieval_tokens=rows[0]['n'] if complete else None,
        reply_tokens=replies,
        decode_tokens=replies - REPLIES if replies is not None else None,
        gpu_samples=len(samples),
        transition_samples=transitions,
        decode_samples=decoded,
        sampled_replies=covered,
    )
