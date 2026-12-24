"""Architecture exceptions: runtime scenarios cannot detect dormant imports or I/O."""

import ast
import subprocess
import sys
import unittest
from pathlib import Path


class Boundaries(unittest.TestCase):
    def test_decisions_only_depend_on_pure_helpers(self):
        path = Path('autonomous_inference_lab/decisions.py')
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                self.assertIn(node.module, {'dataclasses', 'enum', 'math'})
            elif isinstance(node, ast.Import):
                for name in node.names:
                    self.assertIn(name.name, {'dataclasses', 'enum', 'math'})
            elif isinstance(node, ast.Name):
                self.assertNotIn(node.id, {'open', 'print', 'input', '__import__'})

    def test_read_only_dashboard_does_not_load_execution_stack(self):
        imports = subprocess.check_output([sys.executable, '-B', '-c',
            'import autonomous_inference_lab.lab, sys; print(*sys.modules)'], text=True).split()
        for name in ('run', 'server', 'panel', 'profiler', 'quality', 'offload'):
            self.assertNotIn('autonomous_inference_lab.' + name, imports)
