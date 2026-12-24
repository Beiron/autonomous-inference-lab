"""Read an inference search ledger without exposing prompts or completions."""

import argparse
import json
from pathlib import Path

from .decisions import Phase, PhaseStats
from .failures import diagnose
from .overhead import comparison, cost_line
from .phases import hypothesis, phase_report, value


def describe(config):
    return (
        f'CPU experts {config["cpu"]}, MTP {config["depth"]}, KV {config["key"]}/{config["value"]}, '
        f'{config["threads"]} threads, batch {config["batch"]}/{config["ubatch"]}'
    )


def trace_interpretation(deep, decode):
    if decode and (decode.get('power_limited') or decode.get('thermal_limited')):
        return 'Inconclusive: a clock limit was sampled during panel decode.'
    long_ms = deep['large_ms']
    if not long_ms:
        return 'No internal GPU gaps over 100 µs were recorded.'
    late_ms = sum(
        p['ms']
        for p in deep['pairs']
        if (p['before'], p['after'], p['submission']) == ('D→H', 'H→D', 'late')
    )
    if late_ms <= long_ms / 2:
        return 'Ambiguous: late D→H then H→D gaps did not exceed half of recorded long-gap time.'
    prefix = (
        f'Late D→H then H→D gaps accounted for {late_ms / long_ms:.1%} of recorded long-gap time. '
    )
    groups = deep.get('dot_samples')
    if not groups:
        return prefix + 'CPU sample counts unavailable.'
    inside, outside = groups['inside'], groups['outside']
    counts = (
        f'GGML dot-product samples: {inside["dot"]}/{inside["total"]} inside these gaps, '
        f'{outside["dot"]}/{outside["total"]} elsewhere. '
    )
    if min(inside['total'], outside['total']) < 10:
        return prefix + counts + 'Too few samples to compare.'
    if inside['dot'] * outside['total'] <= outside['dot'] * inside['total']:
        return prefix + counts + 'No higher dot-product sample share inside the gaps.'
    return (
        prefix
        + counts
        + 'Higher share inside the gaps. This overlap does not establish a dependency or cause.'
    )


def trace_lines(deep, stats):
    lines = []
    lines.append('- Trace interpretation: ' + trace_interpretation(deep, stats.get(Phase.DECODE)))
    lines.append(
        f'- Trace only: {deep["gap_ms"]:.1f} ms of internal gaps in {deep["duration_ms"]:.1f} ms. '
        f'Boundary gaps excluded: {deep["boundary_ms"]:.2f} ms. Issues: {deep["issues"] or "none"}.'
    )
    for pair in deep['pairs'][:3]:
        lines.append(
            f'- {pair["before"]} → {pair["after"]}: {pair["count"]} gaps over 100 µs, '
            f'{pair["ms"]:.2f} ms total, next API entry {pair["submission"]}.'
        )
    perf = deep['perf']
    lines.append(
        f'- Profiled request including prefill: {perf["instructions"] / perf["cycles"]:.2f} instructions/cycle, '
        f'{perf["cache-misses"]:,} generic cache misses. Timing excluded from tuning.'
    )
    return lines


def diagnostics(row):
    m = row['metrics']
    stats = m['phases']
    lines = ['', f'### {row["run"]} · {describe(row["settings"])}', '', phase_report(stats), '']
    for phase in (Phase.PREFILL, Phase.DECODE):
        if phase in stats:
            hint = hypothesis(PhaseStats(**stats[phase]), row['settings']['cpu'], m['min_free'])
            lines.append(f'- {phase} hypothesis: {hint}')
    if Phase.FOLLOW in stats and Phase.DECODE in stats:
        decode = stats[Phase.DECODE]['seconds']
        total = decode + stats[Phase.FOLLOW]['seconds']
        if total:
            lines.append(f'- Generation took {decode / total:.1%} of timed follow-up wall time.')
    if extra := m.get('observations'):
        lines.extend('- ' + note for note in extra.get('evidence', []))
        gaps = ' / '.join(value(extra.get('gap_p' + p)) for p in ('50', '95', '99'))
        lines.extend(
            [
                f'- Prompt reuse {extra["reuse_pct"]:.1f}%; draft accepted {value(extra.get("draft_pct"))}%; '
                f'retrieval {extra["codes"]}/3.',
                f'- Text chunk gaps p50 / p95 / p99: {gaps} ms. Estimated GPU J/token: {value(extra.get("gpu_j_per_token"))}.',
            ]
        )
    if deep := m.get('deep'):
        lines.extend(trace_lines(deep, stats))
    if host := m.get('host'):
        lines.append(
            '- Host peaks (probe time is median): '
            + ', '.join(f'{k}={v:g}' for k, v in host.items())
        )
    return lines


def history_note(config):
    if not config.get('history'):
        return []
    signals = config.get('history_signals', [])
    wins = sum(s['confirmed'] for s in signals)
    return [
        f'History for ordering only: {wins} confirmed and {len(signals) - wins} rejected transitions. No timings reused.',
        '',
    ]


def header(config):
    return [
        f'# {config["window"]:,}-token window · single-stream decode',
        '',
        f'Initial: {describe(config["initial"])}.',
        '',
        'Six replies per panel. Decode is measured from the first streamed content. '
        'Prefill uses input tokens divided by uncached time to first token.',
        '',
        '| Run | Decode tok/s | Prefill tok/s | Follow-up ms | Free MiB (min) | GPU busy % |',
        '|---|---:|---:|---:|---:|---:|',
    ]


def decision_lines(row):
    if row['state'] == 'checked':
        results = ', '.join(
            f'{key}: {"pass" if ok else "FAIL"}' for key, ok in row['checks'].items()
        )
        lines = ['- Quality smoke checks: ' + results]
        if row.get('arithmetic'):
            lines.append(f'- Arithmetic result: {row["arithmetic"]}')
        return lines
    if row['state'] == 'skipped':
        return ['- Diagnostic skipped: ' + row['reason']]
    if row['state'] == 'decision':
        return [f'- {describe(row["tested"])}: {row["reason"]}.']
    return []


def panel_details(folder, row, latest_only, detail):
    if row['metrics'].get('phases'):
        if latest_only:
            detail.clear()
        detail.extend(diagnostics(row))
    panel = folder / row['run']
    if audit := row['metrics'].get('audit'):
        detail.append(
            f'- Accounting: {audit["requests"]} requests, {audit["reply_tokens"]} reply tokens; '
            f'{audit["processed_tokens"]} processed + {audit["cached_tokens"]} cached = '
            f'{audit["input_tokens"]} input tokens. GPU samples in {audit["sampled_replies"]}/6 decodes.'
        )
        if audit['warnings']:
            detail.append('- Telemetry warnings: ' + ', '.join(audit['warnings']))
    if (panel / 'runner.json').is_file():
        detail.append(cost_line(panel))


def report(folder, *, latest_only=False):
    config = json.loads((folder / 'config.json').read_text())
    lines = history_note(config) + header(config)
    rates: list[float] = []
    decisions: list[str] = []
    detail: list[str] = []
    status = 'No panels recorded.'
    for line in (folder / 'ledger.jsonl').read_text().splitlines(keepends=True):
        if not line.endswith('\n'):
            break
        row = json.loads(line)
        state = row['state']
        if state == 'started':
            status = f'Last started: {row["run"]}. No completion recorded yet.'
        elif state == 'invalid':
            failure = diagnose(row.get('reason', ''))
            status = f'Stopped: invalid panel {row["run"]} ({failure.code}). {failure.advice}'
        elif state in ('measured', 'profiled'):
            m = row['metrics']
            if config.get('overhead'):
                rates.append(m['decode'])
            lines.append(
                f'| {row["run"]} | {m["decode"]:.2f} | {m["prefill"]:.0f} | '
                f'{m["follow_ms"]:.0f} | {m["min_free"]} | {m["gpu_busy"]:.1f} |'
            )
            status = 'Panel measured. No final decision yet.'
            panel_details(folder, row, latest_only, detail)
        elif state == 'finished':
            if config.get('overhead'):
                status = 'Overhead comparison complete. All panels retain the GPU watchdog.'
                if len(rates) == 3 and min(rates) > 0:
                    decisions.append(comparison(rates, config.get('monitored_first', False)))
            else:
                status = (
                    f'Search complete. Provisional configuration: {describe(row["incumbent"])}.'
                )
        else:
            decisions.extend(decision_lines(row))
    return '\n'.join([*lines, '', *decisions, *detail, '', status, 'Not qualified or installed.'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    print(report(parser.parse_args().folder))
