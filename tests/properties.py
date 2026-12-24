"""Generated scenarios run separately so unittest discovery needs only Python."""

import unittest
from dataclasses import replace

from hypothesis import given, settings, strategies as st

from autonomous_inference_lab.decisions import Limits, Metrics, verdict
from autonomous_inference_lab.run import search
from autonomous_inference_lab.server import Settings


rates = st.integers(min_value=1, max_value=10000)
counts = st.integers(min_value=0, max_value=100000)


class SearchProperties(unittest.TestCase):
    @settings(max_examples=300, derandomize=True)
    @given(rates, rates, rates, rates, rates)
    def test_promotion_requires_two_bracketed_wins(self, first, trial, middle, repeat, final):
        base = Settings(0, 0)
        speeds = iter([first, trial, middle, repeat, final, repeat])
        roles = []

        def measure(config, target, role):
            roles.append(role)
            return Metrics(next(speeds), 1000, 500, 2048, 4000, 90)

        best = search(base, [2048], 1, measure, lambda *args: None, Limits(7000, 1024))
        # Integer cross-products give an independent oracle for the strict 3% threshold.
        won = trial * 100 > max(first, middle) * 103
        confirmed = won and repeat * 100 > max(middle, final) * 103
        self.assertEqual('confirmation' in roles, won)
        self.assertEqual(best, replace(base, value='q4_0') if confirmed else base)

    @settings(max_examples=200, derandomize=True)
    @given(rates, rates, rates, rates, rates)
    def test_control_order_cannot_change_a_verdict(self, a, b, speed, prefill, latency):
        before = Metrics(a, b, a, a, 4000, 90)
        after = Metrics(b, a, b, b, 4000, 90)
        trial = Metrics(speed, prefill, latency, 2048, 4000, 90)
        self.assertEqual(verdict(before, trial, after), verdict(after, trial, before))

    @settings(max_examples=200, derandomize=True)
    @given(counts, counts, counts, counts, counts, counts)
    def test_higher_memory_cost_cannot_rescue_rejected_placement(self, cap, reserve, used, free, cost, more):
        limits = Limits(cap, reserve)
        if not limits.allows(used, free, cost):
            self.assertFalse(limits.allows(used, free, cost + more))
