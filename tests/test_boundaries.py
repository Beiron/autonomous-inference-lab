"""Structural exceptions: workflow tests cannot detect dormant imports, I/O or size drift."""

import ast
import subprocess
import sys
import unittest
from pathlib import Path

PACKAGE = 'autonomous_inference_lab'
CORE = {
    '__init__',
    'decisions',
    'phases',
    'proposals',
    'observations',
    'accounting',
    'history',
    'failures',
}
SHARED = {'config', 'overhead', 'inference_panel'}
ADAPTERS = {
    'device',
    'environment',
    'server',
    'panel',
    'host',
    'telemetry',
    'quality',
    'profiler',
    'gaps',
}
READ_ONLY = {'lab', 'progress', 'report', 'plot', 'demo', 'overhead_report'}
RUNNERS = {'run', 'cli', 'offload', 'probe_cost', 'past_runs'}
ALLOWED = {
    **dict.fromkeys(CORE, CORE),
    **dict.fromkeys(SHARED, CORE | SHARED),
    **dict.fromkeys(ADAPTERS, CORE | SHARED | ADAPTERS),
    **dict.fromkeys(READ_ONLY, CORE | SHARED | READ_ONLY),
    **dict.fromkeys(RUNNERS, CORE | SHARED | ADAPTERS | RUNNERS | {'report'}),
}
PURE_IMPORTS = {'math', 'statistics', 'collections.abc', 'typing', 'dataclasses', 'enum'}


def imports(node):
    if isinstance(node, ast.Import):
        yield from (alias.name for alias in node.names)
    if isinstance(node, ast.ImportFrom):
        module = node.module or ''
        if node.level:
            module = PACKAGE + ('.' + module if module else '')
        if module == PACKAGE:
            yield from (PACKAGE + '.' + alias.name for alias in node.names)
        else:
            yield module


class Boundaries(unittest.TestCase):
    def test_module_direction_and_size(self):
        for path in Path(PACKAGE).rglob('*.py'):
            if path.name.startswith('test_'):
                continue
            name = path.stem
            with self.subTest(module=name):
                self.assertIn(name, ALLOWED, 'Classify the new module before importing it')
                text = path.read_text()
                lines = text.splitlines()
                self.assertLessEqual(len(lines), 300)
                for node in ast.walk(ast.parse(text)):
                    for source in imports(node):
                        if source.startswith(PACKAGE + '.'):
                            self.assertIn(
                                source.split('.')[1], ALLOWED[name], f'{name}:{node.lineno}'
                            )
                        elif name in CORE:
                            self.assertIn(source, PURE_IMPORTS, f'{name}:{node.lineno}')
                    if name in CORE:
                        self.assertNotIsInstance(node, ast.AsyncFunctionDef)
                        if isinstance(node, ast.Name):
                            self.assertNotIn(
                                node.id, {'open', 'print', 'input', '__import__', 'exec', 'eval'}
                            )
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        body = lines[node.lineno - 1 : node.end_lineno]
                        count = sum(
                            bool(line.strip()) and not line.lstrip().startswith('#')
                            for line in body
                        )
                        self.assertLessEqual(count, 40, f'{name}.{node.name}: {count} lines')

    def test_read_only_dashboard_does_not_load_execution_stack(self):
        modules = subprocess.check_output(
            [
                sys.executable,
                '-B',
                '-c',
                'import autonomous_inference_lab.lab, sys; print(*sys.modules)',
            ],
            text=True,
        ).split()
        for name in ADAPTERS | RUNNERS:
            self.assertNotIn(PACKAGE + '.' + name, modules)
