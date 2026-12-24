"""Summarize six-reply long-context panels offline. Never output prompt or reply text."""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import median


@dataclass(frozen=True)
class Sample:
    tag: str
    tokens: int
    cached: int
    generated: int
    ttft: float
    speed: float
    found: int | None
    drafted: int | None
    accepted: int | None


def count(value):
    if type(value) is not int or value < 0:
        raise ValueError('expected a nonnegative integer count')
    return value


def timing(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError('expected a positive finite measurement')
    return value


def parse_sample(row, window):
    if not isinstance(row, dict) or not isinstance(row.get('tag'), str) or not row['tag'].strip():
        raise ValueError('missing configuration tag')
    tokens, cached, generated = (count(row[k]) for k in ('input', 'cached', 'n'))
    if not tokens or not generated or tokens + generated > window or row.get('truncated'):
        raise ValueError('invalid length or truncated response')
    if cached + count(row['processed']) != tokens:
        raise ValueError('processed and cached counts do not match input')
    found = count(row['found']) if 'found' in row else None
    if found is not None and (found > 3 or cached):
        raise ValueError('expected uncached three-code retrieval')
    draft, accepted = row.get('draft'), row.get('accepted')
    if draft is not None or accepted is not None:
        if count(accepted) > count(draft):
            raise ValueError('accepted more tokens than drafted')
    return Sample(
        row['tag'],
        tokens,
        cached,
        generated,
        timing(row['ttft']),
        timing(row['tps']),
        found,
        draft,
        accepted,
    )


def panel_line(probe, replies, output):
    if probe.found is None or len(replies) != 6:
        raise ValueError('expected one retrieval and six replies')
    for r in replies:
        if r.found is not None or r.generated != output or abs(r.tokens - probe.tokens) > 24:
            raise ValueError('unmatched input length, retrieval or short generation in panel')
    speeds = [r.speed for r in replies]
    follow = median(round(r.ttft * 1000) for r in replies) / 1000
    reuse = sum(r.cached for r in replies) / sum(r.tokens for r in replies)
    drafts = sum(r.drafted or 0 for r in replies)
    acceptance = '—'
    if drafts and all(r.drafted is not None for r in replies):
        acceptance = f'{sum(r.accepted for r in replies) / drafts:.1%}'
    return (
        f'| {probe.tokens:,} | {median(speeds):.2f} ({min(speeds):.2f}–{max(speeds):.2f}) '
        f'| {probe.ttft:.3f} | {follow:.4f} | {reuse:.1%} | {acceptance} | {probe.found}/3 |'
    )


def report(lines, window, output=256):
    samples = [parse_sample(json.loads(line), window) for line in lines if line.strip()]
    if len({s.tag for s in samples}) != 1:
        raise ValueError('expected one configuration per ledger')
    if samples[0].found is None and samples[0].tokens <= 128 and samples[0].generated <= 16:
        samples = samples[1:]
    if not samples or len(samples) % 7:
        raise ValueError('empty or incomplete panel')
    rows = [
        '| Input target | Median decode tok/s (range) | Uncached TTFT s | Median follow-up s | '
        'Prefix reused | Draft accepted | Codes found |',
        '|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for i in range(0, len(samples), 7):
        rows.append(panel_line(samples[i], samples[i + 1 : i + 7], output))
    return '\n'.join(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ledger', type=Path)
    parser.add_argument('--window', type=int, required=True)
    parser.add_argument('--output-tokens', type=int, default=256)
    args = parser.parse_args()
    try:
        with args.ledger.open(encoding='utf-8') as stream:
            print(report(stream, args.window, args.output_tokens))
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
