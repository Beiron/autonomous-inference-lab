import json
import unittest
from dataclasses import replace

from autonomous_inference_lab.overhead_report import parse_block, summarize


class OverheadReport(unittest.TestCase):
    def setUp(self):
        rates = [
            [98, 101, 102],
            [98, 100, 102],
            [98, 99, 102],
            [97, 100, 101],
            [96, 100, 100],
            [95, 100, 99],
        ]
        self.blocks = [
            parse_block(json.dumps(dict(folder=str(i), order='BMB' if i < 3 else 'MBM', rates=r)))
            for i, r in enumerate(rates)
        ]

    def test_known_one_sided_limits(self):
        for blocks in (self.blocks, self.blocks[::-1]):
            report = summarize(blocks)
            self.assertIn('BMB mean 0.000%; MBM mean 2.000%; balanced mean 1.000%', report)
            self.assertIn('lower 0.130%, upper 1.870%', report)
            self.assertIn('SD: 1.000 percentage points', report)

    def test_unbalanced_reused_and_partial_runs_do_not_get_limits(self):
        first, *rest = self.blocks
        for blocks in (
            rest,
            [first, *self.blocks],
            [rest[0], *rest],
            [replace(first, order='MBM'), *rest],
        ):
            with self.assertRaises(ValueError):
                summarize(blocks)

    def test_reject_invalid_measurements_and_orders(self):
        for rates in ([1, 2], [1, True, 2], [1, -3, 2], [1, float('nan'), 2], [1, 2, 0]):
            with self.assertRaises(ValueError):
                parse_block(json.dumps(dict(folder='one', order='BMB', rates=rates)))
        with self.assertRaises(ValueError):
            parse_block('{"folder":"one","order":"BBB","rates":[1,2,3]}')
