import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .decisions import Metrics, Phase, Settings
from .device import Device
from .host import Host, Thread, deltas
from .observations import decode_evidence, gpu_energy, observations, percentile
from .phases import phase_stats
from .quality import Arithmetic, Checks, tool_check
from .run import execute


class ObservationTests(unittest.TestCase):
    def test_guest_and_thread_deltas_exclude_reused_threads(self):
        a = Host(
            0,
            [(100, 10)],
            {2: Thread(1, 1, 0, 1), 3: Thread(2, 2, 0, 1)},
            100,
            500,
            700,
            0,
            0,
            0,
            None,
        )
        b = replace(
            a,
            at=1,
            cores=[(200, 30)],
            read_bytes=2**20,
            threads={2: Thread(1 + os.sysconf('SC_CLK_TCK'), 1, 10**6, 3), 3: Thread(9, 8, 0, 1)},
        )
        result = deltas(a, b, True)
        self.assertEqual(result['core_pct'], [80])
        self.assertEqual(result['thread_pct'], {'2': 100})
        self.assertEqual(result['sched_wait_ms_s'], 1)
        self.assertEqual(result['switches_s'], 2)
        self.assertIsNone(result['write_mib_s'])
        self.assertEqual(result['read_mib_s'], 1)
        self.assertNotIn('sched_wait_ms_s', deltas(a, b))

    def test_diagnostic_evidence_uses_only_decode_and_keeps_unknowns(self):
        sample = dict(
            phase='decode', host_probe_ms=1, read_mib_s=4, major_faults_s=89, sched_wait_ms_s=0.25
        )
        notes = decode_evidence([sample] * 3 + [dict(sample, phase='load', read_mib_s=1000)] * 4)
        self.assertIn('4.00 MiB/s', notes[0])
        self.assertIn('0.25 thread-ms/s', notes[1])
        self.assertFalse(decode_evidence([dict(phase='decode', host_probe_ms=1)] * 10))

    def test_energy_excludes_prefill_and_missing_intervals(self):
        events = [
            dict(timestamp=t, phase=phase)
            for t, phase in enumerate(['warmup', 'decode', 'gap', 'decode', 'done'])
        ]
        samples = [dict(elapsed=i, watts=w) for i, w in enumerate([500, 100, 100, 200, 200])]
        self.assertEqual(gpu_energy(events, samples), 300)
        self.assertIsNone(gpu_energy(events, samples[:-1]))
        self.assertIsNone(gpu_energy(events, []))

    def test_weighted_reuse_and_chunk_percentiles(self):
        rows = [
            dict(ttft=1, found=3),
            dict(input=100, cached=80, n=5, processed=20, wall_tps=5, gaps_ms=[1, 2]),
            dict(input=300, cached=280, n=5, processed=20, wall_tps=10, gaps_ms=[6, 90]),
        ]
        data = observations(rows, [], [])
        self.assertEqual(data['reuse_pct'], 90)
        self.assertEqual(data['gap_p95'], 90)
        self.assertIsNone(percentile([], 0.95))
        self.assertNotIn('gpu_joules', data)

    def test_diagnostics_and_quality_are_separate_from_search(self):
        root = 'autonomous_inference_lab.run.'
        with (
            tempfile.TemporaryDirectory() as d,
            patch(root + 'gpu', return_value=Device(900, 15100, 4, 600, 300)),
            patch(root + 'sp.check_output', return_value='fixture'),
            patch(root + 'run_panel') as panel,
        ):
            args = SimpleNamespace(
                out=Path(d) / 'first',
                server='fixture',
                minutes=1,
                lengths=[130000],
                vram_limit_mib=16000,
                min_free_mib=512,
                window=131072,
                trials=0,
                theory='fixture',
                resume_from=None,
                diagnose=True,
                quality=True,
                deep=False,
                offload_mib=None,
            )
            phases = {Phase.DECODE: phase_stats([dict(busy=55)] * 10, 5, 23)}
            control = Metrics(60, 2000, 400, 964, 15420, 65, phases)
            panel.side_effect = [
                control,
                replace(control, decode=100),
                Checks({'arithmetic': False}, Arithmetic.EXPLANATION),
            ]
            execute(args, Settings(12, 2))
            rows = list(map(json.loads, (args.out / 'ledger.jsonl').read_text().splitlines()))
            self.assertEqual(
                [r['state'] for r in rows],
                ['started', 'measured', 'started', 'profiled', 'started', 'checked', 'finished'],
            )
            self.assertFalse(rows[-1]['smoke_passed'])
            self.assertFalse(rows[-1]['qualified'])
            self.assertIn('arithmetic: FAIL', (args.out / 'summary.md').read_text())
            self.assertIn('correct-number-extra-text', (args.out / 'summary.md').read_text())
            args.out = Path(d) / 'second'
            args.quality = False
            panel.side_effect = [replace(control, phases=None)]
            execute(args, Settings(12, 2))
            self.assertIn('Diagnostic skipped', (args.out / 'summary.md').read_text())

    def test_confirmed_near_full_win_automatically_gets_smoke_checks(self):
        root = 'autonomous_inference_lab.run.'
        with (
            tempfile.TemporaryDirectory() as d,
            patch(root + 'gpu', return_value=Device(900, 15100, 4, 600, 300)),
            patch(root + 'sp.check_output', return_value='fixture'),
            patch(root + 'run_panel') as panel,
        ):
            args = SimpleNamespace(
                out=Path(d) / 'win',
                server='fixture',
                minutes=1,
                lengths=[130000],
                vram_limit_mib=16000,
                min_free_mib=512,
                window=131072,
                trials=1,
                theory='fixture',
                resume_from=None,
                diagnose=False,
                quality=False,
                deep=False,
                offload_mib=None,
            )
            control = Metrics(60, 2000, 400, 1300, 15084, 65)
            win = replace(control, decode=75)
            panel.side_effect = [
                control,
                win,
                control,
                win,
                control,
                win,
                Checks({'arithmetic': True}),
            ]
            execute(args, Settings(12, 2))
            self.assertEqual(panel.call_args.args[-1], 'quality')
            last = json.loads((args.out / 'ledger.jsonl').read_text().splitlines()[-1])
            self.assertTrue(last['smoke_passed'])
            self.assertFalse(last['qualified'])

    def test_offload_diagnostic_uses_winners_telemetry_not_trailing_control(self):
        root = 'autonomous_inference_lab.run.'
        with (
            tempfile.TemporaryDirectory() as d,
            patch(root + 'gpu', return_value=Device(900, 15100, 4, 600, 300)),
            patch(root + 'sp.check_output', return_value='fixture'),
            patch(root + 'run_panel') as panel,
        ):
            args = SimpleNamespace(
                out=Path(d) / 'placement',
                server='fixture',
                minutes=1,
                lengths=[4096],
                vram_limit_mib=16000,
                min_free_mib=512,
                window=8192,
                trials=1,
                theory='fixture',
                resume_from=None,
                diagnose=True,
                quality=False,
                deep=False,
                offload_mib=230,
            )
            control = Metrics(60, 2000, 400, 1600, 14784, 90)
            win = replace(
                control, decode=75, phases={Phase.DECODE: phase_stats([dict(busy=55)] * 10, 5, 23)}
            )
            panel.side_effect = [control, win, control, win, control, win]
            execute(args, Settings(12, 2))
            rows = list(map(json.loads, (args.out / 'ledger.jsonl').read_text().splitlines()))
            self.assertEqual(rows[-2]['state'], 'profiled')
            self.assertEqual(rows[-2]['settings']['cpu'], 11)
            self.assertEqual(rows[-1]['incumbent'], rows[-2]['settings'])

    def test_wrong_call_is_not_executed(self):
        calls = []

        def api(route, body):
            calls.append(route)
            message = {'tool_calls': [{'id': '1', 'function': dict(name='other', arguments='{}')}]}
            return {'choices': [{'message': message}]}

        self.assertFalse(tool_check(api))
        self.assertEqual(len(calls), 1)
