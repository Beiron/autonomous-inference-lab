import unittest
from dataclasses import replace

from .decisions import Limits, Metrics, Settings, verdict
from .offload import sweep
from .proposals import fits


class OffloadTests(unittest.TestCase):
    def setUp(self):
        self.limits = Limits(16000, 512)
        self.base = Settings(12, 2)
        self.control = Metrics(60, 2000, 400, 961, 15423, 65)
        self.measured = []

    def run_sweep(self, available, speed):
        def measure(config, target, role):
            self.measured.append((config.cpu, config.value))
            if config.value == 'q8_0':
                return self.control
            free = available - (12 - config.cpu) * 230
            return replace(
                self.control,
                min_free=free,
                peak_used=16384 - free,
                decode=speed if config.cpu == 11 else 60,
            )

        return sweep(self.base, 130000, 2, 230, measure, lambda *args: None, verdict, self.limits)

    def test_skip_when_too_tight(self):
        self.assertFalse(fits(self.control, 230, self.limits))
        self.assertEqual(self.run_sweep(1150, 80), self.base)
        self.assertEqual(self.measured, [(12, 'q8_0'), (12, 'q4_0'), (12, 'q8_0')])

    def test_separate_cache_from_layer_and_keep_both_controls(self):
        self.assertEqual(self.run_sweep(1300, 59), self.base)
        self.assertEqual(
            self.measured, [(12, 'q8_0'), (12, 'q4_0'), (11, 'q4_0'), (12, 'q4_0'), (12, 'q8_0')]
        )

    def test_speedup_relative_to_slower_cache_is_not_an_original_win(self):
        def measure(config, target, role):
            if config.value == 'q8_0':
                return replace(self.control, decode=74)
            if config.cpu == 12:
                return replace(self.control, min_free=1300, peak_used=15084)
            return replace(self.control, decode=70, min_free=1070, peak_used=15314)

        best = sweep(self.base, 130000, 1, 230, measure, lambda *a: None, verdict, self.limits)
        self.assertEqual(best, self.base)

    def test_direct_placement_with_sufficient_headroom(self):
        def measure(config, target, role):
            self.measured.append((config.cpu, config.value))
            return replace(self.control, min_free=1350, peak_used=15034)

        sweep(self.base, 130000, 1, 230, measure, lambda *a: None, verdict, self.limits)
        self.assertEqual(self.measured, [(12, 'q8_0'), (11, 'q8_0'), (12, 'q8_0')])

    def test_confirm_against_original_after_local_win(self):
        self.assertEqual(self.run_sweep(1300, 70), replace(self.base, cpu=11, value='q4_0'))
        self.assertNotIn((10, 'q4_0'), self.measured)
        self.assertEqual(
            self.measured[-5:],
            [(12, 'q8_0'), (11, 'q4_0'), (12, 'q8_0'), (11, 'q4_0'), (12, 'q8_0')],
        )
