import json
import os
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path

from .lab import page, snapshot
from .panel import append


class LabTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / 'auto-20000102-120000'
        self.panel = self.folder / '001-curve-130000'
        self.panel.mkdir(parents=True)
        config = dict(model='/hidden-path/test.gguf', device='GPU, Driver', trials=1, window=131072)
        (self.folder / 'config.json').write_text(json.dumps(config))
        self.log = self.folder / 'ledger.jsonl'
        self.row = dict(run=self.panel.name, settings={'cpu': 12}, target=130000)
        append(self.log, dict(self.row, state='started'))

    def test_follow_partial_live_then_finished_without_raw_text(self):
        append(self.panel / 'panel.jsonl', dict(text='do not share'))
        append(self.panel / 'gpu.jsonl', dict(elapsed=4, busy=65, phase='decode', free=1300))
        with (self.panel / 'gpu.jsonl').open('a') as f:
            f.write('{"partial"')
        live = snapshot(self.root)
        self.assertEqual(live['status'], 'running')
        self.assertEqual(live['panels'][0]['points'][0][:4], [0, 'decode', 65, None])
        append(self.log, dict(self.row, state='measured', metrics=dict(decode=69.6)))
        append(self.log, dict(state='finished'))
        saved = snapshot(self.root)
        self.assertEqual(saved['status'], 'finished')
        self.assertEqual(saved['panels'][0]['decode'], 69.6)
        self.assertNotIn('do not share', page(saved))
        self.assertNotIn('hidden-path', page(saved))

    def test_original_sample_log_anchors_legacy_time_but_recorded_start_wins(self):
        gpu = self.panel / 'gpu.jsonl'
        self.assertEqual(snapshot(self.root)['panels'][0]['start_label'], 'Time unavailable')
        for elapsed in (15, 75):
            append(gpu, dict(elapsed=elapsed, busy=65, phase='decode', free=1300))
        last = datetime(2000, 1, 2, 12, 1, 5).timestamp()
        os.utime(gpu, (last, last))
        self.assertEqual(snapshot(self.root)['panels'][0]['start_label'], '≈ 2000-01-02  12:00:05')
        append(self.log, dict(self.row, state='measured', started_at='2000-01-02T12:00:02+0000'))
        self.assertEqual(snapshot(self.root)['panels'][0]['start_label'], '2000-01-02  12:00:02')

    def test_stale_not_live_and_selection_is_bounded(self):
        from unittest.mock import patch

        with patch('autonomous_inference_lab.lab.time.time', return_value=time.time() + 50):
            result = snapshot(self.root, '../../outside')
        self.assertEqual(result['selected'], self.folder.name)
        self.assertEqual(result['status'], 'stale')
        self.assertNotIn('</script><script>', page({'runs': ['</script><script>']}))

    def test_history_lists_each_experiment_once_without_private_details(self):
        other = self.root / 'auto-20000101-100000'
        other.mkdir()
        (other / 'config.json').write_text('{}')
        ledger = other / 'ledger.jsonl'
        row = dict(self.row, state='started', started_at='2000-01-01T10:00:00+0000')
        append(ledger, row)
        self.assertEqual(snapshot(self.root)['history'][other.name][0]['status'], 'started')
        append(ledger, dict(row, state='measured', metrics=dict(decode=48, deep='private detail')))
        append(
            ledger, dict(row, run='002-control-130000', state='invalid', reason='private detail')
        )
        result = snapshot(self.root)
        self.assertEqual([item['decode'] for item in result['history'][other.name]], [48, None])
        self.assertNotIn('private detail', json.dumps(result))
        self.assertNotIn(self.folder.name, result['history'])

    def test_empty_history(self):
        self.log.unlink()
        self.assertEqual(snapshot(self.root), {'runs': []})
