"""Validate past search decisions and order only the current admissible choices."""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

from .decisions import Metrics, Phase, PhaseStats, Settings, Verdict, verdict

Row = Mapping[str, Any]


@dataclass(frozen=True)
class Signal:
    base: Settings
    trial: Settings
    confirmed: bool


def ordered(
    base: Settings, eligible: Iterable[Settings], signals: Iterable[Signal]
) -> list[Settings]:
    wins: set[Settings] = set()
    misses: dict[Settings, int] = {}
    for signal in signals:
        if signal.base != base:
            continue
        if signal.confirmed:
            wins.add(signal.trial)
        else:
            misses[signal.trial] = misses.get(signal.trial, 0) + 1

    def rank(trial: Settings) -> int:
        if trial in wins:
            return -1
        return int(misses.get(trial, 0) >= 2)

    return sorted(eligible, key=rank)


def _settings(raw: Row) -> Settings:
    settings = Settings(**raw)
    if any(type(raw[field.name]) is not field.type for field in fields(Settings)):
        raise ValueError('incomplete or mistyped settings')
    return settings


def _metrics(row: Row, role: str, settings: Settings, target: int) -> Metrics:
    if (
        row['state'] != 'measured'
        or row['target'] != target
        or _settings(row['settings']) != settings
    ):
        raise ValueError('mismatched measurement')
    if row['run'].partition('-')[2] != f'{role}-{target}':
        raise ValueError('unexpected panel role')
    data = dict(row['metrics'])
    # The reader checks accounting before replay. Only comparison inputs are needed here.
    data.pop('audit', None)
    phases = data.pop('phases', None)
    decode = phases.get(Phase.DECODE) if phases is not None else None
    if any(
        type(value) not in (int, float) or not math.isfinite(value) or value <= 0
        for value in (data['decode'], data['prefill'], data['follow_ms'], data['min_free'])
    ):
        raise ValueError('invalid metric')
    return Metrics(
        **data, phases={Phase.DECODE: PhaseStats(**decode)} if decode is not None else None
    )


def _comparison(
    base: Settings, before: Metrics, target: int, panels: list[Row], decision: Row
) -> tuple[Signal, Metrics]:
    trial = _settings(decision['tested'])
    if trial == base:
        raise ValueError('unchanged trial')
    candidate = _metrics(panels[0], 'candidate', trial, target)
    control = _metrics(panels[1], 'control', base, target)
    reason = verdict(before, candidate, control)
    count = 2
    if reason == Verdict.WIN:
        repeat = _metrics(panels[2], 'confirmation', trial, target)
        after = _metrics(panels[3], 'control', base, target)
        reason = verdict(control, repeat, after)
        control = after
        count = 4
    confirmed = reason == Verdict.WIN
    if confirmed:
        control = _metrics(panels[4], 'new-control', trial, target)
        count += 1
    if (
        len(panels) != count
        or reason != decision['reason']
        or reason in (Verdict.INVALID, Verdict.LIMITED)
    ):
        raise ValueError('unverified comparison')
    if _settings(decision['incumbent']) != (trial if confirmed else base):
        raise ValueError('inconsistent incumbent')
    return Signal(base, trial, confirmed), control


def _results(rows: Sequence[Row]) -> Iterable[Row]:
    pending = None
    for row in rows[:-1]:
        if pending is None and row['state'] in ('measured', 'checked'):
            raise ValueError('missing panel start')
        if pending is not None:
            if row['state'] not in ('measured', 'checked') or any(
                row[key] != pending[key] for key in ('run', 'target', 'settings')
            ):
                raise ValueError('unmatched panel start')
            pending = None
        if row['state'] == 'started':
            pending = row
        elif row['state'] != 'skipped':
            yield row
    if pending is not None:
        raise ValueError('unfinished panel')


def _replay(rows: Sequence[Row], base: Settings, target: int) -> tuple[Signal, ...]:
    signals: list[Signal] = []
    seen = {base}
    panels: list[Row] = []
    control = None
    checked = None
    for row in _results(rows):
        state = row['state']
        if checked:
            raise ValueError('unexpected row after quality check')
        if state == 'measured' and '-curve-' in row['run'] and not signals and not panels:
            control = _metrics(row, 'curve', base, row['target'])
            if row['target'] != target:
                control = None
        elif state == 'measured':
            panels.append(row)
        elif state == 'decision' and control is not None:
            signal, control = _comparison(base, control, target, panels, row)
            if signal.trial in seen:
                raise ValueError('duplicate trial')
            seen.add(signal.trial)
            signals.append(signal)
            if signal.confirmed:
                base = signal.trial
            panels.clear()
        elif state == 'checked' and _settings(row['settings']) == base and row['target'] == target:
            if not row['checks'] or not all(value is True for value in row['checks'].values()):
                raise ValueError('failed smoke check')
            checked = True
        else:
            raise ValueError('not a completed search')
    final = rows[-1]
    if panels or final['state'] != 'finished' or _settings(final['incumbent']) != base:
        return ()
    return tuple(signals) if final['smoke_passed'] is checked else ()


def derive(rows: Sequence[Row], initial: Settings, target: int) -> tuple[Signal, ...]:
    """Use only matched, non-sweep search ledgers. Missing or corrupt evidence has no effect."""
    try:
        return _replay(rows, initial, target)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError):
        return ()
