"""Exercise the CLI, process lifecycle, real HTTP stream, ledger and consumers together."""

import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from autonomous_inference_lab.lab import snapshot

# Replace only host-specific probes and the shared hardware lock in the child.
BOOT = """
import os, signal
from pathlib import Path
from autonomous_inference_lab import device, run, server
if os.environ.get('BACKGROUND_TEST'):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
server.idle = lambda: device.Device(100, 8000, 0, 2000, 200)
server.pcie_reader = lambda: None
run.open = lambda path, mode: (Path.home() / 'test.lock').open(mode)
run.main()
"""


class Workflow(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / 'auto-20000101-000000'
        self.server = Path(shutil.copy(Path(__file__).with_name('fake_server.py'), self.root))
        self.server.chmod(0o700)
        probe = self.root / 'nvidia-smi'
        probe.write_text("""#!/bin/sh
case "$1" in
  --query-gpu=name,*) echo 'Simulated,fixture,8192' ;;
  --query-gpu=memory.used,*) echo '4000,4192,90,2000,200,40,120,60,Not Active,Not Active,1000' ;;
  --query-compute-apps=pid) if [ -f "$HOME/compute" ]; then read -r pid < "$HOME/compute"; echo "$pid"; fi ;;
  *) exit 1 ;;
esac
""")
        probe.chmod(0o700)
        (self.root / 'python3').symlink_to(sys.executable)
        self.env = dict(
            HOME=temp.name, PATH=temp.name, TMPDIR=temp.name, PYTHONDONTWRITEBYTECODE='1'
        )

    def benchmark(self, model, *, overhead=False, reverse=False, resume=None, history=False):
        path = self.root / model
        if not path.exists():
            path.touch()
        self.env['TEST_OUT'] = str(self.folder)
        workload = (
            ['8192', '--lengths', '7800']
            if model == 'winner.gguf'
            else ['4096', '--lengths', '2048']
        )
        if model == 'resume.gguf':
            workload.insert(2, '1024')
        args = [
            sys.executable,
            '-B',
            '-c',
            BOOT,
            '--execute',
            '--server',
            str(self.server),
            '--model',
            str(path),
            '--theory',
            'fixture only',
            '--vram-limit-mib',
            '7000',
            '--window',
            *workload,
            '--trials',
            '0' if overhead else '1',
            '--out',
            str(self.folder),
        ]
        if history:
            args.append('--history')
        if resume:
            args.extend(['--resume-from', str(resume)])
        if overhead:
            args.append('--overhead')
        if reverse:
            args.append('--monitored-first')
        with subprocess.Popen(
            args,
            env=self.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            text=True,
        ) as proc:
            try:
                output, _ = proc.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                raise
        failed = model in ('broken.gguf', 'drift.gguf', 'invisible.gguf', 'stop.gguf') or (
            model == 'resume.gguf' and not resume
        )
        self.assertEqual(proc.returncode, int(failed), output)
        for log in self.folder.glob('*/server.log'):
            self.assertIn('fixture stopped', log.read_text())
        return [
            json.loads(line) for line in (self.folder / 'ledger.jsonl').read_text().splitlines()
        ]

    def status(self):
        args = [
            sys.executable,
            '-B',
            '-m',
            'autonomous_inference_lab.progress',
            str(self.folder),
            '--once',
            '--json',
        ]
        text = subprocess.check_output(args, text=True, env=self.env, timeout=5)
        self.assertNotIn(str(self.root), text)
        self.assertNotIn('fixture79', text)
        return json.loads(text)

    def test_confirmed_win_requires_quality_and_never_qualifies_truncated_tool_reply(self):
        rows = self.benchmark('winner.gguf')
        roles = [
            r['run'].split('-', 1)[1].rsplit('-', 1)[0] for r in rows if r['state'] == 'started'
        ]
        self.assertEqual(
            roles,
            ['curve', 'candidate', 'control', 'confirmation', 'control', 'new-control', 'quality'],
        )
        self.assertEqual(rows[-1]['incumbent']['value'], 'q4_0')
        self.assertEqual(rows[-2]['settings'], rows[-1]['incumbent'])
        self.assertEqual(
            [k for k, v in rows[-2]['checks'].items() if not v], ['synthetic-tool-roundtrip']
        )
        self.assertFalse(rows[-1]['smoke_passed'])
        self.assertFalse(rows[-1]['qualified'])
        status = self.status()
        self.assertEqual(status['state'], 'finished')
        self.assertEqual(status['incumbent'], rows[-1]['incumbent'])
        self.assertEqual(len(status['measurements']), 6)
        self.assertEqual(status['measurements'][-1]['panel'], '006-new-control-7800')
        self.assertFalse(status['smoke_passed'])
        self.assertFalse(status['qualified'])

    def test_active_stop_interrupts_stream_and_releases_lock(self):
        rows = self.benchmark('stop.gguf')
        self.assertEqual([r['state'] for r in rows], ['started', 'invalid'])
        self.assertIn('stop requested', rows[-1]['reason'])
        status = self.status()
        self.assertEqual(status['failure'], 'cancelled')
        self.assertEqual(status['state'], 'invalid')
        self.assertFalse((self.root / 'compute').exists())
        with (self.root / 'test.lock').open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_resume_remeasures_target_and_unfinished_candidate(self):
        interrupted = self.benchmark('resume.gguf')
        self.assertEqual(interrupted[-1]['state'], 'invalid')
        old = self.folder
        with (old / 'ledger.jsonl').open('a') as f:
            f.write('{"state":')
        self.folder = self.root / 'auto-20000101-000001'
        rows = self.benchmark('resume.gguf', resume=old)
        self.assertEqual(rows[0]['state'], 'resumed')
        self.assertEqual(
            [r['run'] for r in rows if r['state'] == 'started'],
            ['001-curve-2048', '002-candidate-2048', '003-control-2048'],
        )
        self.assertEqual(rows[-1]['state'], 'finished')

    def test_two_matching_rejections_reorder_but_do_not_replace_fresh_measurements(self):
        for i in range(3):
            self.folder = self.root / f'auto-20000101-00000{i}'
            rows = self.benchmark('normal.gguf', history=i == 2)
            trials = [r for r in rows if r['state'] == 'measured' and '-candidate-' in r['run']]
            self.assertEqual(len(trials), 1)
            self.assertEqual(trials[0]['settings']['value'], 'q8_0' if i == 2 else 'q4_0')
        config = json.loads((self.folder / 'config.json').read_text())
        self.assertEqual(len(config['history_signals']), 2)
        self.assertEqual(trials[0]['settings']['ubatch'], 1024)
        self.assertEqual(len(self.status()['measurements']), 3)
        self.assertNotIn('environment', self.status())
        self.assertNotIn('comparison_key', json.dumps(snapshot(self.root)))

    def test_slower_candidate_retains_control_and_replays_without_text(self):
        rows = self.benchmark('normal.gguf')
        self.assertEqual(rows[-2]['reason'], 'no clear decode gain')
        self.assertEqual(rows[-1]['incumbent']['value'], 'q8_0')
        self.assertFalse(rows[-1]['qualified'])
        data = snapshot(self.root)
        self.assertEqual(data['status'], 'finished')
        audit = rows[1]['metrics']['audit']
        self.assertTrue(audit['valid'])
        self.assertEqual(audit['requests'], 7)
        self.assertEqual(audit['reply_tokens'], 1536)
        self.assertEqual(audit['processed_tokens'] + audit['cached_tokens'], audit['input_tokens'])
        self.assertEqual(self.status()['measurements'][0]['reply_tokens'], 1536)
        self.assertIn('Accounting: 7 requests', (self.folder / 'summary.md').read_text())
        for panel in data['panels']:
            self.assertRegex(panel['start_label'], r'^\d{4}-\d{2}-\d{2} +\d{2}:\d{2}:\d{2}$')
        self.assertEqual([p['settings']['value'] for p in data['panels']], ['q8_0', 'q4_0', 'q8_0'])
        report = subprocess.check_output(
            [sys.executable, '-B', '-m', 'autonomous_inference_lab.report', str(self.folder)],
            text=True,
            env=self.env,
            timeout=5,
        )
        self.assertEqual(report.strip(), (self.folder / 'summary.md').read_text().strip())
        self.assertIn('fixture79', next(self.folder.glob('*/panel.jsonl')).read_text())
        self.assertNotIn('fixture79', report + json.dumps(data))

    def test_overhead_keeps_guards_and_changes_only_extra_probes(self):
        rows = self.benchmark('normal.gguf', overhead=True)
        panels = [r for r in rows if r['state'] == 'measured']
        self.assertEqual(
            [p['run'].split('-')[1] for p in panels], ['baseline', 'monitored', 'baseline']
        )
        self.assertEqual([bool(p['metrics']['host']) for p in panels], [False, True, False])
        for p in panels:
            self.assertEqual(p['settings'], panels[0]['settings'])
            self.assertEqual(p['metrics']['min_free'], 4192)
            cost = json.loads((self.folder / p['run'] / 'runner.json').read_text())
            self.assertGreater(cost['cpu'], 0)
            self.assertGreater(cost['wall'], 0)
        summary = (self.folder / 'summary.md').read_text()
        self.assertEqual(summary.count('completed helpers'), 3)
        self.assertIn('Baseline spread:', summary)
        self.assertFalse(rows[-1]['qualified'])

    def test_reversed_overhead_reports_monitored_spread(self):
        rows = self.benchmark('normal.gguf', overhead=True, reverse=True)
        roles = [r['run'].split('-')[1] for r in rows if r['state'] == 'measured']
        self.assertEqual(roles, ['monitored', 'baseline', 'monitored'])
        self.assertIn('Monitored spread:', (self.folder / 'summary.md').read_text())

    def test_cache_drift_stops_comparison(self):
        rows = self.benchmark('drift.gguf', overhead=True)
        self.assertEqual(rows[-1]['state'], 'invalid')
        self.assertIn('workload changed', rows[-1]['reason'])
        self.assertNotIn('Baseline spread:', (self.folder / 'summary.md').read_text())

    def test_background_launch_restores_graceful_shutdown(self):
        # Noninteractive shells start background jobs with SIGINT ignored.
        self.env['BACKGROUND_TEST'] = '1'
        rows = self.benchmark('invisible.gguf')
        self.assertIn('not visible', rows[-1]['reason'])
        self.assertFalse((self.root / 'compute').exists())

    def test_invisible_ready_server_stops_before_prompt_measurement(self):
        rows = self.benchmark('invisible.gguf')
        self.assertEqual(rows[-1]['state'], 'invalid')
        self.assertIn('not visible', rows[-1]['reason'])
        self.assertEqual(rows[-1]['failure'], 'gpu_visibility')
        self.assertEqual(self.status()['failure'], 'gpu_visibility')
        self.assertIn('driver', snapshot(self.root)['panels'][0]['insight'])
        self.assertFalse(list(self.folder.glob('*/requests.jsonl')))

    def test_stale_status_is_not_confirmation_of_cancellation(self):
        self.folder.mkdir()
        (self.folder / 'config.json').write_text('{"trials":1, "model":"private name"}')
        log = self.folder / 'ledger.jsonl'
        log.write_text('{"state":"started","run":"001-curve-2048"}\n{"partial"')
        os.utime(log, (1, 1))
        (self.folder / 'STOP').touch()
        status = self.status()
        self.assertEqual(status['state'], 'stale')
        self.assertTrue(status['stop_requested'])
        self.assertNotIn('failure', status)
        log.write_text('{"state":"invalid","reason":"private error"}\n')
        self.assertNotIn('private', json.dumps(self.status()))

    def test_shutdown_heartbeat_replaces_stale_decode(self):
        panel = self.folder / '001-curve-2048'
        panel.mkdir(parents=True)
        (self.folder / 'config.json').write_text('{"trials":1}')
        ledger = self.folder / 'ledger.jsonl'
        ledger.write_text('{"state":"started","run":"001-curve-2048"}\n')
        gpu = panel / 'gpu.jsonl'
        gpu.write_text('{"phase":"decode"}\n')
        for path in (ledger, gpu):
            os.utime(path, (1, 1))
        (panel / 'shutdown').touch()
        status = self.status()
        self.assertEqual(status['state'], 'running')
        self.assertEqual(status['phase'], 'shutdown')

    def test_interrupted_stream_is_recorded_not_ranked(self):
        rows = self.benchmark('broken.gguf')
        self.assertEqual(rows[-1]['state'], 'invalid')
        self.assertIn('interrupted completion', rows[-1]['reason'])
        self.assertEqual(snapshot(self.root)['status'], 'invalid')
        self.assertNotIn('decision', [r['state'] for r in rows])
        self.assertTrue((self.folder / 'summary.md').is_file())
