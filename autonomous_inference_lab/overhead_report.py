"""Summarize six counterbalanced blocks, not individual replies or a single run."""

import argparse
import json
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from statistics import mean

from .overhead import slowdown

T95_DF4 = 2.13184678632665


@dataclass(frozen=True)
class Block:
    folder: str
    order: str
    loss_pct: float


def parse_block(line: str) -> Block:
    row = json.loads(line)
    if (
        not isinstance(row, dict)
        or not isinstance(row.get('folder'), str)
        or not row['folder'].strip()
    ):
        raise ValueError('missing block identifier')
    if row.get('order') not in ('BMB', 'MBM') or not isinstance(row.get('rates'), list):
        raise ValueError('expected BMB or MBM and a list of rates')
    return Block(
        row['folder'].strip(), row['order'], 100 * slowdown(row['rates'], row['order'] == 'MBM')
    )


def summarize(blocks: list[Block]) -> str:
    if len(blocks) != 6 or len({b.folder for b in blocks}) != 6:
        raise ValueError('expected six distinct blocks')
    groups = [[b.loss_pct for b in blocks if b.order == order] for order in ('BMB', 'MBM')]
    if any(len(group) != 3 for group in groups):
        raise ValueError('expected three blocks in each order')
    centers = [mean(group) for group in groups]
    estimate = mean(centers)
    # Two fitted order means leave four residual degrees of freedom.
    rss = sum(
        (x - center) ** 2 for group, center in zip(groups, centers, strict=True) for x in group
    )
    sd = sqrt(rss / 4)
    margin = T95_DF4 * sd / sqrt(6)
    return '\n'.join(
        [
            'Incremental monitoring slowdown (positive means slower)',
            'In run order: ' + ', '.join(f'{b.order} {b.loss_pct:+.3f}%' for b in blocks),
            f'BMB mean {centers[0]:.3f}%; MBM mean {centers[1]:.3f}%; balanced mean {estimate:.3f}%.',
            f'Within-order residual SD: {sd:.3f} percentage points.',
            f'Separate one-sided 95% limits: lower {estimate - margin:.3f}%, upper {estimate + margin:.3f}%.',
            'Assumes independent blocks with similar variance and approximately normal residuals.',
            'Check workload, telemetry, clock limits, order effects and drift before interpreting the 1% target.',
        ]
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'ledger', type=Path, help='Batch JSONL: one folder, order and three rates per block'
    )
    args = parser.parse_args()
    try:
        with args.ledger.open() as stream:
            print(summarize([parse_block(line) for line in stream]))
    except (OSError, ValueError, OverflowError) as error:
        parser.error(str(error))
