"""Synthetic offline smoke tests, not a coding benchmark or release qualification."""

import json
import re
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum

from .decisions import Phase
from .panel import CODES, append, prompts


class Arithmetic(StrEnum):
    EXACT = 'exact'
    FORMAT = 'correct-number-wrong-format'
    EXPLANATION = 'correct-number-extra-text'
    WRONG = 'wrong-number'
    UNKNOWN = 'ambiguous-or-missing'
    TRUNCATED = 'truncated'


@dataclass(frozen=True)
class Checks:
    checks: dict[str, bool]
    arithmetic: Arithmetic | None = None


def arithmetic_result(actual: str, expected: str, finish: str | None) -> Arithmetic:
    if finish == 'length':
        return Arithmetic.TRUNCATED
    if actual == expected:
        return Arithmetic.EXACT
    number = r'[+-]?[0-9]+(?:\.[0-9]+)?'
    if re.fullmatch(number, actual):
        return Arithmetic.FORMAT if Decimal(actual) == Decimal(expected) else Arithmetic.WRONG
    # A number merely mentioned in a longer calculation may not be the answer.
    match = re.fullmatch(
        rf'(?:the (?:answer|result|total) is|(?:final )?answer:|total:)\s*({number})\.?',
        actual,
        re.IGNORECASE,
    )
    if not match:
        return Arithmetic.UNKNOWN
    return Arithmetic.EXPLANATION if Decimal(match[1]) == Decimal(expected) else Arithmetic.WRONG


def tool_request():
    tool = dict(
        type='function',
        function=dict(
            name='stock_count',
            description='Look up units for a SKU.',
            parameters=dict(
                type='object', properties={'sku': {'type': 'string'}}, required=['sku']
            ),
        ),
    )
    messages = [
        dict(role='user', content='Call stock_count for SKU B42. Then reply with only the count.')
    ]
    body = dict(
        messages=messages,
        temperature=0,
        max_tokens=96,
        tools=[tool],
        chat_template_kwargs=dict(enable_thinking=False),
    )
    return body, messages


def tool_check(api):
    body, messages = tool_request()
    choice = api('v1/chat/completions', body)['choices'][0]
    if choice.get('finish_reason') == 'length':
        return False
    message = choice['message']
    calls = message.get('tool_calls') or []
    if len(calls) != 1:
        return False
    call = calls[0]
    try:
        args = json.loads(call['function']['arguments'])
    except (ValueError, KeyError, TypeError):
        return False
    if (
        call['function'].get('name') != 'stock_count'
        or args != {'sku': 'B42'}
        or not call.get('id')
    ):
        return False
    # Never execute generated code or call a real tool.
    messages.extend([message, dict(role='tool', tool_call_id=call['id'], content='{"count":37}')])
    choice = api('v1/chat/completions', body)['choices'][0]
    reply = choice['message']
    return (
        choice.get('finish_reason') != 'length'
        and not reply.get('tool_calls')
        and (reply.get('content') or '').strip() == '37'
    )


def chat_cases():
    return [
        ('instruction', 'Return only this word: READY', 'READY'),
        (
            'arithmetic',
            '120 minus 25 percent, then add 8 percent tax. Return only the number with two decimals.',
            '97.20',
        ),
        (
            'code-trace',
            'What does this Python print? Reply only with the number.\nprint(sum(x*x for x in range(6) if x%2))',
            '35',
        ),
    ]


def retrieved(api, length):
    _, stem, needle, _ = prompts(api, length)
    r = api(
        'completion',
        dict(
            prompt=stem + needle,
            n_predict=64,
            temperature=0,
            stream=True,
            cache_prompt=False,
            seed=123,
        ),
        index=0,
    )
    codes = r['text'].replace(',', ' ').split()
    return r['input'] == length and codes == list(CODES)


def check(api, window, target, folder, trace):
    if api('props')['default_generation_settings']['n_ctx'] != window:
        raise ValueError('wrong active window')
    tests = {}
    arithmetic = None

    def record(name, passed, diagnostic=None):
        tests[name] = bool(passed)
        row = dict(name=name, passed=bool(passed))
        if diagnostic is not None:
            row['diagnostic'] = diagnostic
        append(folder / 'checks.jsonl', row)

    for length in (window // 2, target):
        record(f'retrieval-{length}', retrieved(api, length))
    trace.mark(Phase.QUALITY)
    cases = chat_cases()
    for name, question, expected in cases:
        response = api(
            'v1/chat/completions',
            dict(
                messages=[dict(role='user', content=question)],
                temperature=0,
                max_tokens=64,
                chat_template_kwargs=dict(enable_thinking=False),
            ),
        )
        choice = response['choices'][0]
        actual = (choice['message'].get('content') or '').strip()
        append(
            folder / 'answers.jsonl',
            dict(name=name, expected=expected, actual=actual, finish=choice.get('finish_reason')),
        )
        finish = choice.get('finish_reason')
        if name == 'arithmetic':
            arithmetic = arithmetic_result(actual, expected, finish)
            record(name, arithmetic == Arithmetic.EXACT, arithmetic)
        else:
            record(name, actual == expected and finish != 'length')
    record('synthetic-tool-roundtrip', tool_check(api))
    return Checks(tests, arithmetic)
