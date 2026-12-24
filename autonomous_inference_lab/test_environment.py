import json
import os
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .environment import Environment, capture, same_environment


class EnvironmentTests(unittest.TestCase):
    def setUp(self) -> None:
        host = SimpleNamespace(machine='fixture', sysname='Test', release='private-kernel')
        self.enterContext(patch('os.uname', return_value=host))
        self.enterContext(patch('os.cpu_count', return_value=4))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.args = SimpleNamespace(
            server=root / 'private-server',
            model=root / 'private-[model]-00001-of-00002.gguf',
            draft=root / 'private-head.gguf',
            library_dirs=(root / 'private-libs',),
        )
        self.second = root / 'private-[model]-00002-of-00002.gguf'
        for path in (self.args.server, self.args.model, self.second, self.args.draft):
            path.write_bytes(b'fixture')

    def snapshot(self) -> Environment:
        return capture(self.args, 'private-build', 'private-card, private-driver, 8192 MiB', 200)

    def test_round_trip_and_privacy(self) -> None:
        current = asdict(self.snapshot())
        text = json.dumps(current, allow_nan=False)
        self.assertNotIn('private-', text)
        self.assertNotIn(str(self.second.parent), text)
        saved = json.loads(text)
        self.assertEqual(saved['provenance']['gpu_memory_mib'], 8192)
        self.assertTrue(same_environment(saved, asdict(self.snapshot())))
        self.assertFalse(same_environment(None, None))
        self.assertFalse(same_environment({}, {}))
        saved['provenance']['logical_cpus'] = 8
        self.assertFalse(same_environment(saved, current))

    def test_file_changes_and_missing_shards(self) -> None:
        for path in (self.second, self.args.server, self.args.draft):
            before = self.snapshot()
            path.write_bytes(b'longer fixture')
            self.assertFalse(same_environment(asdict(before), asdict(self.snapshot())))
        before = self.snapshot()
        os.utime(self.second, ns=(0, 0))
        self.assertNotEqual(before.comparison_key, self.snapshot().comparison_key)
        self.second.unlink()
        first, second = self.snapshot().provenance.model
        self.assertEqual(first.size_bytes, 7)
        self.assertIsNone(second.size_bytes)
        self.assertIsNone(second.mtime_ns)
        partial = asdict(self.snapshot())
        self.assertFalse(same_environment(partial, partial))

    def test_runtime_changes(self) -> None:
        initial = capture(self.args, 'build', 'card', 200)
        for args in [('new', 'card', 200), ('build', 'other', 200), ('build', 'card', 205)]:
            self.assertNotEqual(initial.comparison_key, capture(self.args, *args).comparison_key)
        self.args.library_dirs = ()
        self.assertNotEqual(
            initial.comparison_key, capture(self.args, 'build', 'card', 200).comparison_key
        )

    def test_effective_library_location_changes_comparability(self) -> None:
        locations = self.args.library_dirs
        with patch.dict(os.environ, LD_LIBRARY_PATH='/build-a'):
            configured = self.snapshot()
            self.args.library_dirs = ()
            inherited = self.snapshot()
        with patch.dict(os.environ, LD_LIBRARY_PATH='/build-b'):
            self.assertFalse(same_environment(asdict(inherited), asdict(self.snapshot())))
            self.args.library_dirs = locations
            self.assertTrue(same_environment(asdict(configured), asdict(self.snapshot())))
        self.assertNotIn('/build-a', json.dumps(asdict(inherited)))

    def test_partial_mock_inputs(self) -> None:
        self.args.server.unlink()
        args = SimpleNamespace(server=str(self.args.server))
        data = capture(args, 'fixture', 'fixture', 200).provenance
        self.assertIsNone(data.server.size_bytes)
        self.assertEqual(data.model, ())
        self.assertEqual(data.draft, ())
        self.assertIsNone(data.gpu_memory_mib)
