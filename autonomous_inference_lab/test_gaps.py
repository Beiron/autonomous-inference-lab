import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .decisions import Limits, Metrics, Settings
from .gaps import Op, Window, analyze, sample_groups
from .profiler import counters
from .proposals import trace_candidate
from .run import search


class GapTests(unittest.TestCase):
    def test_overlap_submission_and_boundary(self):
        rows = [
            Op(1000, 200000, 'kernel', 0),
            Op(10000, 300000, 'D→H', 100),
            Op(20000, 240000, 'shorter', 0),
            Op(800000, 900000, 'H→D', 700000),
            Op(1000001, 1190000, 'kernel', 890000),
        ]
        d = analyze(rows, [(0, 1200000), (0, 600000)], Window(0, 1200000))
        self.assertAlmostEqual(d['covered_ms'], 0.588999)
        self.assertAlmostEqual(d['boundary_ms'], 0.011)
        self.assertEqual(d['large_count'], 2)
        self.assertEqual(d['gaps'][0]['before'], 'D→H')
        self.assertEqual(d['gaps'][1]['submission'], 'earlier')
        self.assertAlmostEqual(sum(d['cpu_cores']) / 120, 1.5)
        self.assertAlmostEqual(sum(d['gpu_pct']) / 120, 100 * 0.588999 / 1.2, places=3)
        self.assertEqual(trace_candidate(Settings(12, 2), 1300, d, True, 16).cpu, 11)
        self.assertEqual(trace_candidate(Settings(12, 2), 950, d, True, 16).threads, 10)

    def test_only_samples_within_half_open_gaps_count(self):
        samples = [(9, 'a'), (10, 'a'), (19, 'a'), (20, 'b'), (36, 'b')]
        self.assertEqual(
            sample_groups(samples, [(10, 20), (35, 40)]),
            {'inside': {'a': 2, 'b': 1}, 'outside': {'a': 1, 'b': 1}},
        )

    def test_transfer_hint_only_selects_one_trial_and_clean_controls_decide(self):
        data = dict(large_ms=20, pairs=[dict(before='D→H', after='H→D', submission='late', ms=15)])
        runs, decisions = [], []
        base = Settings(12, 2)

        def measure(config, target, role):
            runs.append(config.threads)
            return Metrics(60 if config == base else 56, 2000, 400, 960, 15424, 65)

        with patch('os.cpu_count', return_value=16):
            winner = search(
                base,
                [130000],
                1,
                measure,
                lambda *r: decisions.append(r),
                Limits(16000, 512),
                deep=data,
            )
        self.assertEqual(runs, [8, 10, 8])
        self.assertEqual(winner, base)
        self.assertEqual(decisions[0][1], 'no clear decode gain')

    def test_incomplete_pattern_is_not_a_trigger(self):
        data = dict(
            large_ms=20, pairs=[dict(before='D→H', after='H→D', submission='earlier', ms=20)]
        )
        self.assertIsNone(trace_candidate(Settings(12, 2), 1500, data, True, 16))

    def test_empty_or_misaligned_trace_fails_closed(self):
        for ops in ([], [Op(80, 90, 'kernel', None)]):
            with self.assertRaises(ValueError):
                analyze(ops, [(0, 100)], Window(0, 100))

    def test_perf_rejects_missing_or_multiplexed_counts(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'perf.txt'
            path.write_text('100;;cycles:u;12;100.00;;\n')
            with self.assertRaises(ValueError):
                counters(path)
            path.write_text('100;;cycles:u;12;33.00;;\n')
            with self.assertRaises(ValueError):
                counters(path)
