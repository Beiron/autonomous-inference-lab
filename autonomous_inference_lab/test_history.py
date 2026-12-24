"""Synthetic search ledgers. No server, hardware probes or saved runs."""

import unittest
from dataclasses import asdict, replace
from typing import Any

from .decisions import Limits, Metrics, Phase, Settings
from .history import Signal, derive, ordered
from .phases import phase_stats
from .proposals import prioritized
from .run import search

BASE = Settings(4, 2)
TARGET = 8192
LIMITS = Limits(12000, 1024)
CONTROL = Metrics(50, 200, 80, 2048, 10000, 90)
GPU = replace(BASE, cpu=3)
DEPTH = replace(BASE, depth=1)
THREADS = replace(BASE, threads=6)


def ledger(*rates: tuple[int, ...]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    speeds = iter(speed for trial in rates for speed in trial)

    def measure(settings: Settings, target: int, role: str) -> Metrics:
        entry = dict(
            run=f'{len(rows):03}-{role}-{target}', target=target, settings=asdict(settings)
        )
        rows.append(dict(entry, state='started'))
        speed = next(speeds) if role in ('candidate', 'confirmation') else 50
        result = replace(CONTROL, decode=speed)
        rows.append(dict(entry, state='measured', metrics=asdict(result)))
        return result

    def record(trial: Settings, reason: str, incumbent: Settings) -> None:
        rows.append(
            dict(state='decision', tested=asdict(trial), reason=reason, incumbent=asdict(incumbent))
        )

    best = search(BASE, [1024, TARGET], len(rates), measure, record, LIMITS)
    rows.append(dict(state='finished', incumbent=asdict(best), qualified=False, smoke_passed=None))
    return rows


class History(unittest.TestCase):
    def test_only_confirmed_changes_advance_the_exact_base(self) -> None:
        rows = ledger((50,), (60, 60), (60, 60))
        self.assertEqual(
            derive(rows, BASE, TARGET),
            (
                Signal(BASE, GPU, False),
                Signal(BASE, DEPTH, True),
                Signal(DEPTH, replace(DEPTH, cpu=3), True),
            ),
        )
        self.assertEqual(derive(rows, THREADS, TARGET), ())
        self.assertEqual(derive(rows, BASE, 1024), ())

    def test_failed_repeat_is_not_a_win(self) -> None:
        self.assertEqual(derive(ledger((60, 51)), BASE, TARGET), (Signal(BASE, GPU, False),))

    def test_reject_incomplete_inconsistent_and_diagnostic_evidence(self) -> None:
        rows = ledger((60, 60))
        for index in range(len(rows)):
            with self.subTest(index=index):
                self.assertEqual(derive(rows[:index] + rows[index + 1 :], BASE, TARGET), ())
        for state in ('invalid', 'profiled', 'resumed', 'started'):
            self.assertEqual(derive([*rows[:-1], dict(state=state), rows[-1]], BASE, TARGET), ())
        for role in ('monitored', 'baseline', 'cache-control', 'original-control', 'combined'):
            bad = [dict(row, run=row.get('run', '').replace('candidate', role)) for row in rows]
            self.assertEqual(derive(bad, BASE, TARGET), ())
        for change in (
            dict(tested=asdict(BASE)),
            dict(incumbent=asdict(BASE)),
            dict(reason='no clear decode gain'),
        ):
            self.assertEqual(
                derive([*rows[:-2], dict(rows[-2], **change), rows[-1]], BASE, TARGET), ()
            )

    def test_forged_win_cannot_override_verdict(self) -> None:
        for rate in (51, 0, float('nan'), True):
            rows = ledger((60, 60))
            repeat = next(
                row for row in rows if row['state'] == 'measured' and '-confirmation-' in row['run']
            )
            repeat['metrics']['decode'] = rate
            self.assertEqual(derive(rows, BASE, TARGET), ())

    def test_smoke_must_agree_with_checked_panel(self) -> None:
        rows = ledger((60, 60))
        start = dict(state='started', run='020-quality-8192', settings=asdict(GPU), target=TARGET)
        check = dict(start, state='checked', checks={'math': True})
        rows[-1:-1] = [start, check]
        rows[-1]['smoke_passed'] = True
        self.assertEqual(derive(rows, BASE, TARGET), (Signal(BASE, GPU, True),))
        check['checks'] = {'math': False}
        self.assertEqual(derive(rows, BASE, TARGET), ())
        rows[-1]['smoke_passed'] = False
        self.assertEqual(derive(rows, BASE, TARGET), ())

    def test_stable_ties_and_repeated_losses(self) -> None:
        choices = [GPU, DEPTH, THREADS]
        loss = Signal(BASE, GPU, False)
        self.assertEqual(ordered(BASE, choices, [loss, Signal(DEPTH, THREADS, True)]), choices)
        self.assertEqual(ordered(BASE, choices, [loss, loss]), [DEPTH, THREADS, GPU])
        wins = [Signal(BASE, THREADS, True), Signal(BASE, DEPTH, True)]
        self.assertEqual(ordered(BASE, choices, wins), [DEPTH, THREADS, GPU])

    def test_history_never_bypasses_current_guards(self) -> None:
        win = Signal(BASE, GPU, True)
        tight = replace(CONTROL, peak_used=11999)
        allowed = list(prioritized(BASE, tight, LIMITS, 8))
        self.assertNotIn(GPU, allowed)
        self.assertEqual(ordered(BASE, iter(allowed), [win]), allowed)
        limited = replace(phase_stats([], None, 1), samples=3, power_limited=1)
        hot = replace(CONTROL, phases={Phase.DECODE: limited})
        self.assertEqual(ordered(BASE, prioritized(BASE, hot, LIMITS, 8), [win]), [])
