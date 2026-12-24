import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from .config import parse_profile
from .decisions import Limits


class LocalConfiguration(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.env = dict(
            os.environ,
            HOME=temp.name,
            XDG_CONFIG_HOME=temp.name,
            XDG_DATA_HOME=str(self.root / 'data'),
        )
        self.file = self.root / 'autonomous-inference-lab/settings.toml'
        self.file.parent.mkdir()

    def cli(self, *args, ok=True):
        result = subprocess.run(
            [sys.executable, '-B', '-m', 'autonomous_inference_lab.run', *args],
            capture_output=True,
            text=True,
            env=self.env,
            timeout=5,
        )
        self.assertEqual(result.returncode, 0 if ok else 2, result.stderr)
        self.assertEqual(result.stderr if ok else result.stdout, '')
        return result.stdout if ok else result.stderr

    def test_execution_requires_the_literal_flag(self):
        self.file.write_text(Path('examples/settings.toml').read_text())
        self.assertIn(
            'unrecognized arguments: --ex', self.cli('--profile', 'example', '--ex', ok=False)
        )
        self.assertFalse((self.root / 'data').exists())

    def test_agent_plan_is_private_reviewable_and_cannot_execute(self):
        self.file.write_text(Path('examples/settings.toml').read_text())
        out = self.root / 'private' / 'auto-20000101-000000'
        args = (
            '--profile',
            'example',
            '--lengths',
            '32000',
            '--deep',
            '--quality',
            '--diagnose',
            '--out',
            str(out),
            '--theory',
            'private notes',
            '--trials',
            '0',
            '--json',
        )
        text = self.cli(*args)
        plan = json.loads(text)
        self.assertEqual(plan['schema_version'], 1)
        self.assertEqual(plan['run_id'], out.name)
        self.assertEqual(plan['model'], 'example.gguf')
        self.assertEqual(plan['lengths'], [32000])
        self.assertTrue(plan['deep'] and plan['quality_requested'] and plan['diagnose'])
        self.assertIn('missing_model', plan['input_issues'])
        self.assertFalse(plan['executed'] or plan['hardware_checked'])
        self.assertNotIn(str(self.root), text)
        self.assertNotIn('private notes', text)
        self.assertIn('not allowed', self.cli(*args, '--execute', ok=False))
        self.assertFalse(out.parent.exists())

    def test_unconfigured_clone(self):
        paths = ('--server', '/bin/example', '--model', '/model', '--theory', 'test')
        self.assertIn('vram_limit_mib', self.cli(*paths, ok=False))
        self.assertIn('unknown local model', self.cli('--profile', 'example', ok=False))
        text = self.cli(*paths, '--vram-limit-mib', '8192')
        self.assertIn(str(self.root / 'data/autonomous-inference-lab/runs/auto-'), text)
        self.assertFalse((self.root / 'data').exists())

    def test_example_and_overrides(self):
        self.file.write_text(Path('examples/settings.toml').read_text())
        args = ('--profile', 'example')
        self.assertIn(
            'Window: 32768 max used MiB: 11264', self.cli(*args, '--vram-limit-mib', '20000')
        )
        text = self.cli(*args, '--window', '8192', '--vram-limit-mib', '8000')
        self.assertIn('Window: 8192 max used MiB: 8000', text)
        self.assertIn('do not mix', self.cli(*args, '--model', '/another', ok=False))
        link = self.root / 'checkout'
        link.symlink_to(Path.cwd())
        self.assertIn(
            'outside the repository', self.cli(*args, '--out', str(link / 'run'), ok=False)
        )

    def test_invalid_workloads_fail_before_creating_output(self):
        self.file.write_text(Path('examples/settings.toml').read_text())
        out = self.root / 'job'
        for flags, problem in [
            (['--lengths', '32500'], 'output reserve'),
            (['--lengths', '4096', '--quality'], '95%'),
            (['--monitored-first'], 'requires --overhead'),
            (['--overhead', '--deep'], '--trials 0'),
            (['--offload-mib', '256', '--deep'], 'without --deep'),
        ]:
            with self.subTest(flags=flags):
                error = self.cli(
                    '--profile', 'example', '--json', '--out', str(out), *flags, ok=False
                )
                self.assertIn(problem, error)
                self.assertFalse(out.exists())

    def test_bad_settings(self):
        for field in [
            dict(cpu=True),
            dict(window=512),
            dict(model='relative'),
            dict(library_dirs=['/tmp:/other']),
            dict(extra=1),
        ]:
            row = dict(model='/model', server='/server', theory='test') | field
            with self.subTest(field=field), self.assertRaises(ValueError):
                parse_profile({'models': {'example': row}}, 'example')

    def test_both_guards_include_projected_cost(self):
        limits = Limits(8000, 1000)
        self.assertTrue(limits.allows(7800, 1200, 200))
        self.assertFalse(limits.allows(7801, 1200, 200))
        self.assertFalse(limits.allows(7800, 1199, 200))
