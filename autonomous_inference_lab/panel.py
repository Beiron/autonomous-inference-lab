"""Matched, single-stream llama.cpp workload. Only synthetic requests go to loopback."""

import json
import random
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path
from statistics import median

from .decisions import Phase
from .inference_panel import panel_line, parse_sample

QUESTIONS = (
    'Explain how a database index could speed up queries on these records.',
    'Design a dashboard for the store managers.',
    'Write a detailed onboarding guide for the inventory staff.',
    'Propose validation rules and examples for the log format.',
    'Explain how to analyze stock and deliveries using a spreadsheet.',
    'Write a guide to testing a parser for these inventory records.',
)
CODES = ('QZ5716', 'HW8429', 'TP3207')
OUTPUT = 256


def append(path: Path, row: dict):
    with path.open('a') as f:
        f.write(json.dumps(row, allow_nan=False) + '\n')


def inventory_text(size):
    rng = random.Random(921)
    regions = ['northern', 'southern', 'western', 'eastern']
    goods = ['books', 'desks', 'pens', 'notebooks', 'stools']
    return ''.join(
        f'Record {i}: The {rng.choice(regions)} store reported {rng.randrange(1000)} '
        f'{rng.choice(goods)} in stock and ordered {rng.randrange(1000)} more for delivery '
        f'in {rng.randrange(1, 60)} days.\n'
        for i in range(max(7800, size // 16))
    )


def render(api, text):
    return api(
        'apply-template',
        dict(
            messages=[dict(role='user', content=text)],
            chat_template_kwargs=dict(enable_thinking=False),
        ),
    )['prompt']


def prompts(api, target):
    def tok(text):
        return api('tokenize', dict(content=text, add_special=False, parse_special=True))['tokens']

    warm = tok(render(api, 'Reply with OK.'))
    start, end = render(api, 'MARKERHERE').split('MARKERHERE')
    prefix = tok(
        start + 'This is a fictional inventory dataset for a performance test. '
        'I have a question about it below.\n'
    )
    suffix = tok(end)
    marks = [
        tok(f'\nSpecial tracking code for {name}: {code}.\n')
        for name, code in zip(('ALPHA', 'BRAVO', 'CHARLIE'), CODES)
    ]
    needle = (
        tok(
            '\nReturn the three special tracking codes ALPHA, BRAVO and CHARLIE, '
            'in that order. Output just the codes.'
        )
        + suffix
    )
    size = target - len(prefix) - len(needle) - sum(map(len, marks))
    stem = prefix + tok(inventory_text(target))[:size]
    for ratio, mark in zip((0.05, 0.5, 0.95), marks):
        i = int(len(stem) * ratio)
        stem[i:i] = mark
    if size <= 0 or len(stem) + len(needle) != target:
        raise ValueError('unable to fit exact target')
    tails = [
        tok('\nEnd of fictional data. Please give at least 500 words in English. ' + q) + suffix
        for q in QUESTIONS
    ]
    return warm, stem, needle, tails


def client(port, key, trace):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def api(route, body=None, *, index=-1):
        payload = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            f'http://127.0.0.1:{port}/{route}',
            data=payload,
            headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'},
        )
        if route == 'completion':
            return stream(opener, req, trace, index)
        with opener.open(req, timeout=30) as response:
            return json.load(response)

    return api


def completion(item, ttft, elapsed, text, gaps):
    tm = item['timings']
    n = tm['predicted_n']
    return dict(
        input=item['tokens_evaluated'],
        cached=tm['cache_n'],
        processed=tm['prompt_n'],
        ttft=ttft,
        n=n,
        tps=tm['predicted_per_second'],
        text=text,
        prompt_ms=tm.get('prompt_ms'),
        decode_ms=tm.get('predicted_ms'),
        gaps_ms=gaps,
        wall_tps=(n - 1) / (elapsed - (ttft)),
        draft=tm.get('draft_n'),
        accepted=tm.get('draft_n_accepted'),
    )


def stream(opener, req, trace, index):
    phase = Phase.WARMUP if index < 0 else Phase.FOLLOW if index else Phase.PREFILL
    trace.mark(phase, index)
    start = time.monotonic()
    first, previous, text = None, None, ''
    gaps: list[float] = []
    with opener.open(req, timeout=300) as response:
        for line in response:
            if not line.startswith(b'data: ') or line.startswith(b'data: [DONE]'):
                continue
            item = json.loads(line[6:])
            if item.get('content'):
                now = time.monotonic()
                if previous is not None:
                    gaps.append(round(1000 * (now - previous), 3))
                previous = now
                text += item['content']
            if first is None and text:
                first = previous
                if index >= 0:
                    trace.mark(Phase.DECODE if index else Phase.RETRIEVAL, index)
            if not item.get('stop'):
                continue
            elapsed = time.monotonic() - start
            trace.mark(Phase.GAP, index)
            if first is None or item.get('truncated'):
                raise ValueError('empty or truncated completion')
            return completion(item, first - start, elapsed, text, gaps)
    raise ValueError('interrupted completion')


def validate_answer(text):
    words = text.lower().split()
    if len(words) < 50 or re.search(
        r"i (?:cannot|can't|won't|am unable to|am not going to)\b", text[:120].lower()
    ):
        raise ValueError('short answer or suspected refusal')
    if max(Counter(zip(words, words[1:], words[2:], words[3:], words[4:])).values()) >= 5:
        raise ValueError('possible output loop')


def request_reply(api, prompt, index, window):
    n = OUTPUT if index else 64
    if len(prompt) + n > window:
        raise ValueError('insufficient output reserve')
    return api(
        'completion',
        dict(
            prompt=prompt,
            n_predict=n,
            stream=True,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            min_p=0,
            seed=99 + index if index else 123,
            cache_prompt=True,
            return_progress=False,
        ),
        index=index,
    )


def measure(api, target, window, folder, depth):
    if api('props')['default_generation_settings']['n_ctx'] != window:
        raise ValueError('wrong active window')
    warm, stem, needle, tails = prompts(api, target)
    api('completion', dict(prompt=warm, n_predict=8, stream=True, seed=1))
    samples, speeds = [], []
    for index, tail in enumerate([needle, *tails]):
        prompt = stem + tail
        row = request_reply(api, prompt, index, window)
        row['tag'] = folder.name
        if not index:
            row['found'] = sum(code in row['text'] for code in CODES)
        append(folder / 'panel.jsonl', row)
        append(folder / 'requests.jsonl', {k: v for k, v in row.items() if k != 'text'})
        sample = parse_sample(row, window)
        if sample.tokens != len(prompt):
            raise ValueError('server changed prompt length')
        if not index:
            if tuple(re.findall(r'[A-Z]{2}\d{4}', row['text'])) != CODES:
                raise ValueError('retrieval failed')
        else:
            validate_answer(row['text'])
            if sample.generated != OUTPUT or bool(sample.drafted) != bool(depth):
                raise ValueError('incorrect output length or drafting state')
            speeds.append(row['wall_tps'])
        samples.append(sample)
    print(panel_line(samples[0], samples[1:], OUTPUT), flush=True)
    return median(speeds), target / samples[0].ttft, 1000 * median(s.ttft for s in samples[1:])
