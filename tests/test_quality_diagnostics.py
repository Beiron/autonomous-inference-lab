import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from autonomous_inference_lab.panel import CODES
from autonomous_inference_lab.quality import check


def synthetic_api(answer, finish):
    tool = dict(id='test', function=dict(name='stock_count', arguments='{"sku":"B42"}'))
    messages = iter(
        [
            dict(content='READY'),
            dict(content=answer),
            dict(content='35'),
            dict(tool_calls=[tool]),
            dict(content='37'),
        ]
    )

    def api(route, body=None, *, index=-1):
        if route == 'props':
            return dict(default_generation_settings=dict(n_ctx=4096))
        if route == 'completion':
            return dict(text=' '.join(CODES), input=len(body['prompt']))
        return dict(
            choices=[
                dict(
                    message=next(messages),
                    finish_reason=finish
                    if '120 minus' in body['messages'][0]['content']
                    else 'stop',
                )
            ]
        )

    return api


class QualityDiagnostics(unittest.TestCase):
    @patch(
        'autonomous_inference_lab.quality.prompts', lambda api, length: ([], [1] * length, [], [])
    )
    def test_only_exact_answers_pass_and_details_stay_private(self):
        for answer, finish, reason in [
            ('97.20', 'stop', 'exact'),
            ('97.2', 'stop', 'correct-number-wrong-format'),
            ('The answer is 97.20.', 'stop', 'correct-number-extra-text'),
            ('The result is 98.20.', 'stop', 'wrong-number'),
            ('-97.20', 'stop', 'wrong-number'),
            ('97.20 or 98.20', 'stop', 'ambiguous-or-missing'),
            ('Not 97.20', 'stop', 'ambiguous-or-missing'),
            ('print(97.20)', 'stop', 'ambiguous-or-missing'),
            ('97.20', 'length', 'truncated'),
            ('', 'stop', 'ambiguous-or-missing'),
        ]:
            with self.subTest(answer=answer, finish=finish), tempfile.TemporaryDirectory() as tmp:
                result = check(synthetic_api(answer, finish), 4096, 3800, Path(tmp), Mock())
                self.assertEqual(result.arithmetic, reason)
                self.assertEqual(all(result.checks.values()), reason == 'exact')
                rows = (Path(tmp) / 'checks.jsonl').read_text().splitlines()
                self.assertEqual(len(rows), 6)
                self.assertEqual(
                    [r['diagnostic'] for r in map(json.loads, rows) if 'diagnostic' in r], [reason]
                )
                if answer:
                    self.assertNotIn(answer, '\n'.join(rows))
