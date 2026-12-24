"""Deterministic example for the read-only dashboard. No files or hardware required."""

from math import sin


def timeline(i, threads):
    samples = []
    for step in range(101):
        t = step / 2
        wave = sin(t * 3 + i)
        if t < 4:
            phase, busy, cores = 'load', 9, 1.0
        elif t < 30:
            phase, busy, cores = 'uncached-prefill', 85, 2
        else:
            phase, busy, cores = 'decode', 55, threads * 0.7
        samples.append(
            [
                t,
                phase,
                busy + 4 * wave,
                cores + 0.2 * wave,
                35 + busy * 2,
                1600,
                2450,
                25,
                55,
                350,
                120,
            ]
        )
    return samples


def demo():
    panels = []
    for i, (role, threads, rate) in enumerate(
        [('curve', 8, 60), ('candidate', 6, 55), ('control', 8, 61)], 1
    ):
        samples = timeline(i, threads)
        panels.append(
            dict(
                name=f'{i:03}-{role}-32768',
                target=32768,
                status='measured',
                start_label=f'2000-01-01  00:0{i - 1}:00',
                settings=dict(cpu=4, threads=threads, depth=2, key='q8_0', value='q8_0'),
                decode=rate,
                prefill=1260,
                follow=400,
                free=1600,
                points=samples,
                phases=[[0, 'load'], [4, 'uncached-prefill'], [30, 'decode']],
                insight='Simulated example only. No local files or GPU measurements.',
            )
        )
    name = 'auto-20000101-000000'
    return dict(
        demo=True,
        runs=[name],
        selected=name,
        model='Synthetic demo',
        gpu='Simulated GPU',
        panels=panels,
        status='finished',
        window=65536,
        trials=1,
        decisions=['no clear decode gain'],
    )
