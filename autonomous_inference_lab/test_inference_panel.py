import json
import unittest

from .inference_panel import report


class PanelTests(unittest.TestCase):
    def setUp(self):
        probe = dict(
            tag='fixture',
            input=120000,
            cached=0,
            processed=120000,
            n=19,
            ttft=53,
            tps=10,
            found=3,
            text='private response',
        )
        self.rows = [probe] + [
            dict(
                tag='fixture',
                input=120001,
                cached=119501,
                processed=500,
                n=256,
                ttft=0.4,
                tps=60 + i,
                draft=200,
                accepted=100,
            )
            for i in range(6)
        ]

    def render(self):
        return report(map(json.dumps, self.rows), 131072)

    def test_summary_excludes_probe_warmup_and_text(self):
        self.rows.insert(
            0, dict(tag='fixture', input=27, processed=27, cached=0, n=3, ttft=1, tps=2)
        )
        result = self.render()
        self.assertIn('62.50 (60.00–65.00)', result)
        self.assertIn('99.6% | 50.0% | 3/3', result)
        self.assertNotIn('private response', result)

    def test_no_drafting_and_missed_code(self):
        self.rows[0]['found'] = 2
        for row in self.rows[1:]:
            del row['draft'], row['accepted']
        self.assertIn('— | 2/3', self.render())

    def test_reject_invalid_measurements(self):
        for change in (
            dict(tag='other'),
            dict(n=184),
            dict(cached=0),
            dict(truncated=True),
            dict(accepted=201),
            dict(tps=0),
            dict(input=130000, processed=10499),
            dict(input=131000, processed=11499),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                report(map(json.dumps, self.rows[:-1] + [dict(self.rows[-1], **change)]), 131072)

    def test_incomplete_or_cached_probe(self):
        self.rows[0].update(cached=1, processed=119999)
        with self.assertRaises(ValueError):
            self.render()
        self.rows[0].update(cached=0, processed=120000)
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.render()
