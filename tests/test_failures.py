import json
import unittest
from dataclasses import asdict

from autonomous_inference_lab.failures import FailureCode, diagnose


class FailureTests(unittest.TestCase):
    def test_public_codes_for_ledger_reasons(self) -> None:
        cases = {
            'stop requested': 'cancelled',
            'time budget exhausted': 'deadline',
            'power limit changed': 'power_changed',
            'on battery': 'on_battery',
            'host busy; refusing GPU job': 'host_busy',
            'ready server not visible to GPU process monitor; cannot verify isolation': (
                'gpu_visibility'
            ),
            'other GPU workload or incompatible process identifiers': 'gpu_isolation',
            'GPU already exceeds configured limits': 'memory_guard',
            'memory guard: used 4010, free 86 MiB': 'memory_guard',
            'missing GPU samples': 'gpu_samples',
            'low GPU activity; inspect measurements': 'low_activity',
            'server failed to load': 'server_load',
            'startup timeout': 'startup_timeout',
            'server shutdown timed out': 'shutdown_timeout',
            'profiled server did not drain': 'shutdown_timeout',
            'experiment accounting failed': 'accounting',
            'perf failed to attach': 'profiler',
            'decode outside trace clock': 'trace',
            'wrong active window': 'context',
            'retrieval failed': 'retrieval',
            'interrupted completion': 'completion',
            'possible output loop': 'output',
            'accepted more tokens than drafted': 'measurement',
            'overhead workload changed: output, token counts or cache behavior': 'overhead',
            '': 'invalid_panel',
        }
        self.assertEqual(set(cases.values()), set(FailureCode))
        for reason, expected in cases.items():
            with self.subTest(reason=reason):
                failure = diagnose(reason)
                self.assertEqual(failure.code, expected)
                self.assertTrue(failure.advice.strip())

    def test_private_details_cannot_change_public_text(self) -> None:
        private = "Command '['/tmp/synthetic', '--api-key', 'secret123']' timed out\nstop requested"
        for prefix, reference in (
            ('memory guard: ', 'GPU already exceeds configured limits'),
            ('experiment accounting failed: ', 'experiment accounting failed'),
            ('', ''),
            ('stop requested: ', ''),
            ('startup timeout: ', ''),
        ):
            with self.subTest(prefix=prefix):
                failure = diagnose(prefix + private)
                self.assertEqual(failure, diagnose(reference))
                public = json.dumps(asdict(failure))
                for fragment in ('Command', '/tmp', '--api-key', 'secret123', 'stop requested'):
                    self.assertNotIn(fragment, public)
