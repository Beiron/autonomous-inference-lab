"""Draw a local PNG from a complete, matched input curve. Requires Pillow."""

import argparse
import json
from pathlib import Path


def curve(folder):
    config = json.loads((folder / 'config.json').read_text())
    points = []
    for line in (folder / 'ledger.jsonl').read_text().splitlines(keepends=True):
        if not line.endswith('\n'):
            break
        row = json.loads(line)
        if row['state'] != 'measured' or '-curve-' not in row['run']:
            continue
        if row['settings'] != config['initial']:
            raise ValueError('mixed controls')
        points.append((row['target'], row['metrics']['decode']))
    if [size for size, _ in points] != config['lengths']:
        raise ValueError('no complete matched curve in this run')
    return config, points


def caption(text, config, height):
    c = config['initial']
    text(
        70,
        height - 139,
        f'KV: {c["key"]} / {c["value"]}   ·   CPU experts: {c["cpu"]} layers   ·   MTP depth: {c["depth"]}',
        33,
    )
    text(
        70,
        height - 76,
        '6 × 256 tokens per length. Cached synthetic log. Single stream. Prefill excluded.',
        31,
        '#b4c6db',
    )


def plot(folder, title, output):
    from PIL import Image, ImageDraw, ImageFont

    config, points = curve(folder)
    width, height = 1600, 415 + 94 * len(points)
    image = Image.new('RGB', (width, height), '#101a29')
    draw = ImageDraw.Draw(image)

    def text(x, y, label, size, colour='#f3f7fa'):
        font = ImageFont.truetype('OpenSans-Semibold.ttf', size)
        if x + draw.textlength(label, font=font) > width - 35:
            raise ValueError('shorten the chart title or settings label')
        draw.text((x, y), label, font=font, fill=colour, anchor='lt')

    text(70, 55, title, 54)
    text(
        70,
        145,
        f'Input tokens vs. median decode speed  /  {config["window"]:,}-token window',
        40,
        '#b4c6db',
    )
    scale = 915 / max(speed for _, speed in points)
    for index, (size, speed) in enumerate(points):
        y = 245 + index * 94
        text(70, y, f'{size:,}', 40)
        draw.rounded_rectangle((322, y, 322 + speed * scale, y + 46), 7, fill='#48dec1')
        text(1277, y, f'{speed:.1f} tok/s', 39)
    caption(text, config, height)
    with output.open('xb') as f:
        image.save(f, format='PNG')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('title')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    plot(args.folder, args.title, args.output)
