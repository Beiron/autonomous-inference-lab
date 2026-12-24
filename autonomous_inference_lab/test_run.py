import json
import signal
import tempfile
import threading
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from .decisions import Limits, Metrics, Phase, Settings, verdict
from .device import Device
from .panel import CODES, append, measure, stream
from .phases import Boundary, live_hint, summarize
from .plot import curve
from .progress import snapshot
from .proposals import prioritized
from .report import report
from .run import execute, resume, search
from .server import activity, watch
from .telemetry import Trace


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.base = Settings(12, 2)
        self.limits = Limits(16000, 512)
        self.metrics = Metrics(60, 2000, 400, 1300, 15084, 65)

    def test_hybrid_activity_still_rejects_idle_gpu(self):
        idle = Device(900, 15100, 4, 600, 300)
        hybrid = replace(idle, busy=43, clock=2865)
        self.assertEqual(activity([asdict(hybrid)], idle, 12), 43)
        for s, cpu in [(idle, 12), (hybrid, 0), (replace(hybrid, clock=600), 12)]:
            with self.assertRaises(RuntimeError):
                activity([asdict(s)], idle, cpu)

    def test_repeated_win_changes_next_control(self):
        calls, decisions = [], []

        def run(settings, length, role):
            calls.append((settings.cpu, length, role))
            return replace(self.metrics, decode=70 if settings.cpu == 11 else 60)

        best = search(
            self.base, [4096, 130000], 2, run, lambda *args: decisions.append(args), self.limits
        )
        self.assertEqual(best.cpu, 11)
        self.assertEqual([x[0] for x in calls], [12, 12, 11, 12, 11, 12, 11, 10, 11])
        self.assertEqual([x[1] for x in calls], [4096] + [130000] * 8)
        self.assertEqual(len(decisions), 2)

    def test_search_rechecks_both_memory_guards_after_a_confirmed_win(self):
        base = Settings(12, 0)
        for limits in (Limits(14336, 1024), Limits(16000, 2048)):
            trials = []

            def measure(config, target, role, trials=trials):
                if role == 'candidate':
                    trials.append(config)
                if config.value == 'q4_0':
                    return Metrics(70, 2000, 400, 2400, 13984, 65)
                return Metrics(60, 2000, 400, 2048, 14336, 65)

            search(base, [130000], 2, measure, lambda *args: None, limits)
            smaller = replace(base, value='q4_0')
            self.assertEqual(trials, [smaller, replace(smaller, cpu=11)])

    def test_no_growth_when_cap_is_exhausted(self):
        base = Settings(12, 1)
        limits = Limits(self.metrics.peak_used, self.limits.free_mib)
        deep = dict(large_ms=10, pairs=[dict(before='D→H', after='H→D', submission='late', ms=8)])
        trials = list(prioritized(base, self.metrics, limits, 16, deep))
        self.assertEqual(trials[0], replace(base, threads=10))
        self.assertTrue(all(c.cpu == 12 and c.depth <= 1 and c.ubatch == 512 for c in trials))

    def test_plateau_and_failed_confirmation(self):
        decisions = []

        def run(config, length, role):
            return replace(self.metrics, decode=80 if role == 'candidate' else 60)

        self.assertEqual(
            search(self.base, [130000], 10, run, lambda *a: decisions.append(a), self.limits),
            self.base,
        )
        self.assertEqual(len(decisions), 3)

    def test_reject_regressions_and_control_drift(self):
        for change in (dict(prefill=1800), dict(follow_ms=450), dict(min_free=800)):
            trial = replace(self.metrics, decode=70, **change)
            self.assertNotEqual(
                verdict(self.metrics, trial, self.metrics), 'provisional improvement'
            )
        self.assertEqual(
            verdict(
                self.metrics, replace(self.metrics, decode=70), replace(self.metrics, decode=71)
            ),
            'no clear decode gain',
        )

    def test_invalid_measurements_never_win(self):
        for field in ('decode', 'prefill', 'follow_ms', 'min_free'):
            for value in (float('nan'), float('inf'), 0, -1):
                for index in range(3):
                    runs = [self.metrics, replace(self.metrics, decode=70), self.metrics]
                    runs[index] = replace(runs[index], **{field: value})
                    with self.subTest(field=field, value=value, index=index):
                        self.assertEqual(verdict(*runs), 'invalid measurement; inconclusive')

    def test_first_content_marks_the_decode_boundary(self):
        from io import BytesIO

        opener = Mock()
        for index, phase in [(0, Phase.RETRIEVAL), (1, Phase.DECODE)]:
            end = dict(
                stop=True,
                tokens_evaluated=100,
                timings=dict(
                    predicted_n=3,
                    cache_n=0,
                    prompt_n=100,
                    predicted_per_second=65,
                    prompt_ms=250,
                    predicted_ms=31,
                ),
            )
            opener.open.return_value = BytesIO(
                b'data: {"content":""}\ndata: {"content":"abc"}\n'
                + b'data: '
                + json.dumps(end).encode()
                + b'\n'
            )
            trace = Trace(1)
            result = stream(opener, None, trace, index)
            self.assertEqual(trace.events[1].phase, phase)
            self.assertEqual(trace.events[-1].phase, Phase.GAP)
            self.assertEqual(result['prompt_ms'], 250)

    def test_live_hints_do_not_mix_phases(self):
        rows = [dict(phase='uncached-prefill', elapsed=i, free=500, busy=98) for i in range(10)]
        rows.append(dict(phase='decode', elapsed=11, free=1300, busy=55, cpu_cores=4))
        self.assertIn('insufficient', live_hint(rows, 12))
        self.assertIn('possible CPU', live_hint(rows + [rows[-1]] * 2, 12))

    def test_phase_attribution_drives_trials(self):
        events = [
            Boundary(Phase.PREFILL, 0, 0, 0),
            Boundary(Phase.DECODE, 1, 10, 4),
            Boundary(Phase.GAP, 1, 12, 9),
            Boundary(Phase.DECODE, 2, 14, 11),
            Boundary(Phase.DONE, 2, 16, 16),
        ]
        samples = [dict(phase=Phase.DECODE, busy=b) for b in (51, 52, 50)]
        stats = summarize(events, samples + [dict(phase='transition', busy=99)])
        decode = stats[Phase.DECODE]
        self.assertEqual((decode.seconds, decode.cpu_cores, decode.busy), (4, 2.5, 51))
        self.assertIsNone(stats[Phase.PREFILL].busy)
        self.assertIsNone(decode.rx_mib_s)
        control = replace(self.metrics, phases=stats)
        self.assertEqual(next(prioritized(self.base, control, self.limits, 16)).threads, 6)
        self.assertEqual(
            next(prioritized(self.base, replace(control, min_free=800), self.limits, 16)).value,
            'q4_0',
        )
        stats[Phase.DECODE] = replace(decode, thermal_limited=1)
        self.assertFalse(list(prioritized(self.base, control, self.limits, 16)))
        faster = replace(self.metrics, decode=80)
        self.assertIn('inconclusive', verdict(self.metrics, faster, control))

    def fake(self, route, body=None, *, index=-1):
        if route == 'props':
            return {'default_generation_settings': {'n_ctx': 131072}}
        if route == 'apply-template':
            return {'prompt': 'MARKERHERE'}
        if route == 'tokenize':
            return {'tokens': list(range(len(body['content']) // 4))}
        n = body['n_predict']
        words = ' '.join(map(str, range(256)))
        return dict(
            input=len(body['prompt']),
            n=n,
            tps=70,
            wall_tps=69,
            ttft=1,
            cached=0,
            processed=len(body['prompt']),
            draft=100,
            accepted=50,
            text=' '.join(CODES) if n == 64 else words,
        )

    def test_resume_only_committed_decisions_with_fresh_control(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            meta = dict(
                model='local',
                draft='head',
                server='server',
                engine='build',
                device='card',
                power=300,
                window=131072,
                lengths=[4096, 130000],
                engram=True,
                initial=asdict(self.base),
            )
            (folder / 'config.json').write_text(json.dumps(meta))
            log = folder / 'ledger.jsonl'
            for size in meta['lengths']:
                append(
                    log,
                    dict(
                        state='measured',
                        run=f'001-curve-{size}',
                        target=size,
                        metrics=asdict(self.metrics),
                    ),
                )
            trial = replace(self.base, cpu=11)
            append(
                log,
                dict(
                    state='decision',
                    tested=asdict(trial),
                    incumbent=asdict(trial),
                    reason='provisional improvement',
                ),
            )
            append(log, dict(state='invalid', run='004', reason='private failure details'))
            self.assertEqual(resume(folder, meta), (trial, {self.base, trial}, [130000]))
            self.assertNotIn('private failure details', report(folder))
            self.assertIn('invalid panel', report(folder))
            with self.assertRaises(ValueError):
                resume(folder, dict(meta, model='other'))
            append(log, dict(state='finished', incumbent=asdict(trial)))
            with self.assertRaises(ValueError):
                resume(folder, meta)

    def test_complete_run_writes_report_and_keeps_failures_out_of_curve(self):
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
                lengths=[4096, 130000],
                vram_limit_mib=self.limits.used_mib,
                min_free_mib=self.limits.free_mib,
                window=131072,
                trials=1,
                theory='fixture',
                resume_from=None,
                diagnose=False,
                quality=False,
                deep=False,
                offload_mib=None,
            )
            panel.return_value = self.metrics
            execute(args, self.base)
            self.assertEqual(curve(args.out)[1], [(4096, 60), (130000, 60)])
            self.assertIn('no clear decode gain', (args.out / 'summary.md').read_text())
            args.out = Path(d) / 'second'
            panel.side_effect = RuntimeError('watchdog')
            with self.assertRaises(RuntimeError):
                execute(args, self.base)
            with self.assertRaises(ValueError):
                curve(args.out)
            self.assertIn('Stopped: invalid panel', (args.out / 'summary.md').read_text())

    def test_progress_handles_partial_rows_stale_data_and_completion(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / 'config.json').write_text(
                json.dumps(dict(window=131072, trials=3, initial=asdict(self.base)))
            )
            log = folder / 'ledger.jsonl'
            run = folder / '001-curve-130000'
            run.mkdir()
            append(
                log, dict(state='started', run=run.name, settings=asdict(self.base), target=130000)
            )
            (run / 'server.log').write_text('prompt processing, n_tokens =  6144, progress = 0.05')
            (run / 'panel.jsonl').write_text('{"text":"not visible')
            now = log.stat().st_mtime
            text, done = snapshot(folder, now)
            self.assertFalse(done)
            self.assertIn('6,144 / 130,000', text)
            self.assertNotIn('not visible', text)
            self.assertIn('STALE', snapshot(folder, now + 25)[0])
            append(log, dict(state='finished', incumbent=asdict(self.base)))
            self.assertTrue(snapshot(folder, now)[1])

    @patch('autonomous_inference_lab.server.pcie_reader', return_value=None)
    def test_guard_interrupts_only_its_server(self, reader):
        idle = Device(900, 15100, 4, 600, 300)
        for high in (
            replace(idle, used=self.limits.used_mib + 1),
            replace(idle, free=self.limits.free_mib - 1),
            replace(idle, limit=200),
        ):
            with (
                tempfile.TemporaryDirectory() as d,
                patch('autonomous_inference_lab.server.gpu', return_value=high),
            ):
                proc, errors = Mock(), []
                proc.poll.return_value = None
                proc.pid = 1
                trace = Trace(proc.pid)
                trace.mark(Phase.LOAD)
                watch(
                    proc,
                    threading.Event(),
                    Path(d),
                    idle,
                    [],
                    errors,
                    float('inf'),
                    trace,
                    self.limits,
                )
                self.assertIn('guard' if high.limit == 300 else 'power', errors[0])
                proc.send_signal.assert_called_once_with(signal.SIGINT)
                self.assertTrue(errors)

    def test_guard_accounts_for_probe_duration_without_catch_up_bursts(self):
        device = Device(900, 15100, 4, 600, 300)
        proc, stop = Mock(pid=1), Mock()
        proc.poll.return_value = None
        stop.is_set.side_effect = [False, False, False, True]
        clock = [0.0]
        starts = []
        costs = iter([0.082, 0.72, 0.13])

        def probe():
            starts.append(clock[0])
            clock[0] += next(costs)
            return device

        def wait(seconds):
            clock[0] += seconds

        stop.wait.side_effect = wait
        trace = Trace(proc.pid)
        trace.mark(Phase.LOAD)
        errors = []
        with (
            tempfile.TemporaryDirectory() as d,
            patch('autonomous_inference_lab.server.gpu', probe),
            patch('autonomous_inference_lab.device.sp.check_output', return_value=''),
            patch('autonomous_inference_lab.server.time.monotonic', side_effect=lambda: clock[0]),
        ):
            watch(
                proc,
                stop,
                Path(d),
                device,
                [],
                errors,
                float('inf'),
                trace,
                self.limits,
                minimal=True,
            )
        self.assertEqual(errors, [])
        self.assertEqual(starts, [0, 0.5, 1.22])
        self.assertAlmostEqual(clock[0], 1.72)

    def test_offline_panel(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(measure(self.fake, 4096, 131072, Path(d), 2), (69, 4096, 1000))
            self.assertEqual(len((Path(d) / 'panel.jsonl').read_text().splitlines()), 7)

    def test_retrieval_failure_stops_before_decode(self):
        def broken(*args, **kwargs):
            result = self.fake(*args, **kwargs)
            if result.get('n') == 64:
                result['text'] = 'wrong'
            return result

        with (
            tempfile.TemporaryDirectory() as d,
            self.assertRaisesRegex(ValueError, 'retrieval failed'),
        ):
            measure(broken, 4096, 131072, Path(d), 2)
