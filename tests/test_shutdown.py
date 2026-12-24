"""The launcher owns its child even if the caller never finishes initialization."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from autonomous_inference_lab.profiler import launched


class ServerShutdown(unittest.TestCase):
    def test_interruption_before_watchdog_setup_reaps_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cmd = [sys.executable, '-c', 'import time; time.sleep(10)']
            with (
                self.assertRaises(KeyboardInterrupt),
                launched(cmd, folder, subprocess.DEVNULL, None) as proc,
            ):
                raise KeyboardInterrupt
            try:
                self.assertIsNotNone(proc.poll())
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=3)
