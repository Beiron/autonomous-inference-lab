import json
import subprocess as sp
import sys
import tempfile
import unittest
from pathlib import Path


class ProbeCostTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        probe = self.root / 'nvidia-smi'
        probe.write_text(r"""#!/bin/sh
case "$*" in
    --query-gpu=memory.used,*clocks.mem\ --format=csv,noheader,nounits) echo gpu >> "$PATH/calls" ;;
    '--query-compute-apps=pid --format=csv,noheader')
        echo processes >> "$PATH/calls"
        echo 987654321
        echo 987654321 >&2
        if [ -f "$PATH/fail" ]; then exit 1; fi ;;
    *) exit 2 ;;
esac
""")
        probe.chmod(0o700)

    def cli(self, *args):
        return sp.run(
            [sys.executable, '-B', '-m', 'autonomous_inference_lab.probe_cost', *args],
            env={'PATH': str(self.root)},
            capture_output=True,
            text=True,
            timeout=10,
        )

    def test_only_aggregate_costs_for_each_query(self):
        result = self.cli('--execute', '--repetitions', '3')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, '')
        self.assertNotIn('987654321', result.stdout)
        self.assertEqual((self.root / 'calls').read_text().splitlines(), ['gpu', 'processes'] * 3)
        report = json.loads(result.stdout)
        self.assertEqual(report['repetitions'], 3)
        self.assertEqual(set(report['mean_per_query']), {'gpu', 'processes'})
        for cost in report['mean_per_query'].values():
            self.assertEqual(set(cost), {'child_cpu_ms', 'wall_ms'})
            self.assertGreater(cost['child_cpu_ms'], 0)
            self.assertGreater(cost['wall_ms'], 0)

    def test_no_queries_without_opt_in_or_out_of_bounds(self):
        self.assertEqual(self.cli().returncode, 0)
        self.assertEqual(self.cli('--ex').returncode, 2)
        for count in ('0', '101'):
            self.assertEqual(self.cli('--execute', '--repetitions', count).returncode, 2)
        self.assertFalse((self.root / 'calls').exists())

    def test_failure_does_not_expose_output_or_partial_results(self):
        (self.root / 'fail').touch()
        result = self.cli('--execute')
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, '')
        self.assertIn('processes', result.stderr)
        self.assertNotIn('987654321', result.stderr)
