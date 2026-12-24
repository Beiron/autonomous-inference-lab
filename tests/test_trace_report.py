import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from autonomous_inference_lab import gaps, profiler
from autonomous_inference_lab.report import trace_interpretation


class TraceReport(unittest.TestCase):
    def test_trace_to_summary_keeps_only_counts(self):
        ops = [
            gaps.Op(0, 100000, 'kernel', 0),
            gaps.Op(100000, 200000, 'D→H', 0),
            gaps.Op(800000, 1000000, 'H→D', 700000),
        ]
        samples = [(200000 + i, 'GGML dot products') for i in range(10)]
        samples.extend((800000 + i, 'other fixture') for i in range(10))
        data = gaps.analyze(ops, [(0, 1000000)], gaps.Window(0, 1000000), samples)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(profiler, 'extract', return_value=data),
            patch.object(profiler, 'counters', return_value={}),
        ):
            deep = profiler.analyze(Path(tmp), Mock())
            self.assertIn('other fixture', (Path(tmp) / 'cpu-gaps.json').read_text())
        self.assertNotIn('other fixture', json.dumps(deep))
        text = trace_interpretation(deep, None)
        self.assertIn('10/10 inside these gaps, 0/10 elsewhere', text)
        self.assertIn('does not establish', text)
        self.assertIn('clock limit', trace_interpretation(deep, {'power_limited': 1}))
        deep['dot_samples']['outside']['total'] = 0
        self.assertIn('Too few', trace_interpretation(deep, {}))
        del deep['dot_samples']
        self.assertIn('unavailable', trace_interpretation(deep, {}))

    def test_ambiguous_evidence_is_not_a_diagnosis(self):
        pair = dict(before='D→H', after='H→D', submission='late', ms=5)
        for p in (pair, dict(pair, submission='unknown', ms=10), dict(pair, before='H→D', ms=10)):
            self.assertIn('Ambiguous', trace_interpretation(dict(large_ms=10, pairs=[p]), {}))
        self.assertIn('No internal', trace_interpretation(dict(large_ms=0, pairs=[]), {}))
