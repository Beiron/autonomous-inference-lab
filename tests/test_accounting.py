"""Synthetic timed-panel evidence. No server, GPU, or recorded runs."""

import json
import unittest
from dataclasses import asdict
from typing import Any

from autonomous_inference_lab.accounting import audit_panel
from autonomous_inference_lab.decisions import PanelAudit, Phase

Row = dict[str, Any]


class Accounting(unittest.TestCase):
    def setUp(self) -> None:
        common: Row = dict(tag='sensitive', ttft=0.1, tps=100, wall_tps=99, gaps_ms=[])
        self.rows: list[Row] = [dict(common, input=1000, cached=0, processed=1000, n=12, found=3)]
        self.events: list[Row] = []
        self.samples: list[Row] = []

        def mark(phase: Phase, request: int = 0) -> None:
            self.events.append(
                dict(phase=phase, request=request, timestamp=len(self.events), cpu=None)
            )

        mark(Phase.LOAD)
        mark(Phase.PREPARE)
        mark(Phase.WARMUP, -1)
        mark(Phase.GAP, -1)
        mark(Phase.PREFILL)
        mark(Phase.RETRIEVAL)
        mark(Phase.GAP)
        for i in range(1, 7):
            self.rows.append(dict(common, input=1000 + i, cached=980, processed=20 + i, n=256))
            mark(Phase.FOLLOW, i)
            mark(Phase.DECODE, i)
            self.samples.append(
                dict(phase='decode', request=i, elapsed=len(self.events) - 0.5, busy=80)
            )
            mark(Phase.GAP, i)
        mark(Phase.DONE)

    def audit(self) -> PanelAudit:
        return audit_panel(self.rows, self.events, self.samples, 1000)

    def test_pooled_counts_and_first_content_exclusion(self) -> None:
        self.rows[1].update(gaps_ms=[0, 0.3], draft=200, accepted=112, text='secret')
        result = self.audit()
        self.assertTrue(result.valid)
        self.assertEqual((result.errors, result.warnings), ((), ()))
        self.assertEqual(
            (result.requests, result.input_tokens, result.cached_tokens, result.processed_tokens),
            (7, 7021, 5880, 1141),
        )
        self.assertEqual(
            (result.retrieval_tokens, result.reply_tokens, result.decode_tokens), (12, 1536, 1530)
        )
        self.assertEqual((result.decode_samples, result.sampled_replies), (6, 6))
        for private in ('sensitive', 'secret'):
            self.assertNotIn(private, json.dumps(asdict(result)))

    def test_missing_and_extra_requests(self) -> None:
        for rows in ([], self.rows[:-1], self.rows + self.rows[-1:]):
            result = audit_panel(rows, self.events, self.samples, 1000)
            self.assertFalse(result.valid)
            self.assertIsNone(result.reply_tokens)

    def test_bad_request_evidence(self) -> None:
        cases: list[tuple[int, Row]] = [
            (0, dict(found=2)),
            (0, dict(n=65)),
            (0, dict(cached=1, processed=999)),
            (0, dict(input=None)),
            (0, dict(input=999, processed=999)),
            (1, dict(n=255)),
            (2, dict(input=1025, processed=45)),
            (2, dict(cached=0, processed=1002)),
            (3, dict(found=0)),
            (3, dict(processed=True)),
            (4, dict(cached=979)),
            (5, dict(draft=2, accepted=3)),
            (6, dict(accepted=0)),
            (2, dict(tag='other')),
            (3, dict(ttft=float('nan'))),
            (4, dict(wall_tps=0)),
            (4, dict(gaps_ms=[-1])),
            (5, dict(gaps_ms=None)),
            (6, dict(tps=float('inf'))),
            (6, dict(truncated=True)),
        ]
        for index, change in cases:
            with self.subTest(index=index, change=change):
                rows = self.rows.copy()
                rows[index] = rows[index] | change
                self.assertFalse(audit_panel(rows, self.events, self.samples, 1000).valid)

    def test_missing_fields(self) -> None:
        for key in self.rows[0]:
            with self.subTest(key=key):
                rows = [self.rows[0].copy(), *self.rows[1:]]
                del rows[0][key]
                self.assertFalse(audit_panel(rows, self.events, self.samples, 1000).valid)

    def test_boundaries_must_pair_in_time_and_request_order(self) -> None:
        for change in (
            dict(request=True),
            dict(request=2),
            dict(phase='retrieval'),
            dict(timestamp=7),
            dict(timestamp=float('nan')),
            dict(timestamp=None),
        ):
            events = self.events.copy()
            events[8] = events[8] | change
            self.assertIn('phase_sequence', audit_panel(self.rows, events, [], 1000).errors)
        for events in ([], self.events[:-1], self.events + self.events[-1:], self.events[1:]):
            self.assertFalse(audit_panel(self.rows, events, [], 1000).valid)

    def test_fast_replies_and_transition_samples(self) -> None:
        self.samples = [
            dict(elapsed=8, phase='transition', request=1),
            self.samples[0],
            dict(elapsed=8.75, phase='decode', request=1),
        ]
        result = self.audit()
        self.assertTrue(result.valid)
        self.assertIn('incomplete_decode_coverage', result.warnings)
        self.assertEqual(
            (result.transition_samples, result.decode_samples, result.sampled_replies), (1, 2, 1)
        )
        self.samples.clear()
        self.assertTrue(self.audit().valid)
        self.assertIn('no_gpu_samples', self.audit().warnings)

    def test_one_sample_per_long_reply_is_not_sufficient_coverage(self) -> None:
        for event in self.events:
            event['timestamp'] *= 30
        for sample in self.samples:
            sample['elapsed'] *= 30
        result = self.audit()
        self.assertEqual(result.sampled_replies, 6)
        self.assertIn('decode_sampling_outage', result.errors)
        self.assertFalse(result.valid)

    def test_bad_sample_association_is_not_a_bad_stream(self) -> None:
        self.samples[0]['request'] = 2
        self.samples[1]['elapsed'] = float('inf')
        self.samples[2]['phase'] = 'load'
        self.samples[3].clear()
        result = self.audit()
        self.assertTrue(result.valid)
        self.assertIn('unreliable_samples', result.warnings)
        self.assertEqual(result.sampled_replies, 2)
