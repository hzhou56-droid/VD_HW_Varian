"""
This script provides visualization tools to draw the retrieval results as an image.

"""
from __future__ import annotations

import math
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

TILE = 256
MARGIN = 20
GAP = 16
LINE_H = 20
BORDER = (200, 200, 200)


def load_font(size: int = 15):
    try:
        return ImageFont.load_default(size=size)
    except (TypeError, OSError):
        return ImageFont.load_default()


def fit_tile(img: Image.Image, size: int = TILE) -> Image.Image:
    """RGB, scaled to fit within size x size, centred on white."""
    rgb = img.convert("RGB")
    scale = min(size / rgb.width, size / rgb.height)
    new_size = (max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale)))
    rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)
    tile = Image.new("RGB", (size, size), "white")
    tile.paste(rgb, ((size - new_size[0]) // 2, (size - new_size[1]) // 2))
    return tile


def text_tile(text: str, size: int = TILE) -> Image.Image:
    """A light-grey tile showing a (wrapped) text query."""
    tile = Image.new("RGB", (size, size), (243, 243, 243))
    draw = ImageDraw.Draw(tile)
    font = load_font(16)
    lines = textwrap.wrap(f'"{text}"', width=26)[:10]
    y = (size - len(lines) * 22) // 2
    for line in lines:
        draw.text((12, y), line, fill="black", font=font)
        y += 22
    return tile


def _paste(sheet, draw, tile, x, y):
    sheet.paste(tile, (x, y))
    draw.rectangle([x, y, x + tile.width - 1, y + tile.height - 1], outline=BORDER)


def query_sheet(query_tile: Image.Image, query_caption: list[str],
                neighbours: list[tuple[Image.Image, list[str]]], out_path, per_row: int = 5) -> Path:
    """Query tile in the first column, neighbours to its right (wrapping every `per_row`)."""
    font = load_font()
    n = len(neighbours)
    rows = max(1, math.ceil(n / per_row))
    cols = min(per_row, max(n, 1))
    n_lines = max([len(query_caption)] + [len(c) for _, c in neighbours])
    cell_h = TILE + 8 + n_lines * LINE_H
    sep = 2 * GAP  # extra space between query and neighbours
    width = 2 * MARGIN + (cols + 1) * TILE + cols * GAP + sep
    height = 2 * MARGIN + rows * cell_h + (rows - 1) * GAP
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)

    _paste(sheet, draw, query_tile, MARGIN, MARGIN)
    for j, line in enumerate(query_caption):
        draw.text((MARGIN, MARGIN + TILE + 6 + j * LINE_H), line, fill="black", font=font)

    x0 = MARGIN + TILE + GAP + sep
    for i, (img, caption) in enumerate(neighbours):
        r, c = divmod(i, per_row)
        x = x0 + c * (TILE + GAP)
        y = MARGIN + r * (cell_h + GAP)
        _paste(sheet, draw, fit_tile(img), x, y)
        for j, line in enumerate(caption):
            draw.text((x, y + TILE + 6 + j * LINE_H), line, fill="black", font=font)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def pair_sheets(pairs: list[tuple[Image.Image, Image.Image, list[str]]], out_dir, prefix: str = "pairs",
                cols: int = 3, rows: int = 4) -> list[Path]:
    """[left | right] pairs with captions, cols x rows pairs per sheet, saved as <prefix>_01.png, ..."""
    font = load_font()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    inner = 6
    pair_w = 2 * TILE + inner
    n_lines = max([len(c) for _, _, c in pairs], default=1)
    cell_h = TILE + 8 + n_lines * LINE_H
    per_sheet = cols * rows
    paths = []
    for s in range(math.ceil(len(pairs) / per_sheet)):
        chunk = pairs[s * per_sheet:(s + 1) * per_sheet]
        n_rows = math.ceil(len(chunk) / cols)
        width = 2 * MARGIN + cols * pair_w + (cols - 1) * 2 * GAP
        height = 2 * MARGIN + n_rows * cell_h + (n_rows - 1) * GAP
        sheet = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(sheet)
        for k, (left, right, caption) in enumerate(chunk):
            r, c = divmod(k, cols)
            x = MARGIN + c * (pair_w + 2 * GAP)
            y = MARGIN + r * (cell_h + GAP)
            _paste(sheet, draw, fit_tile(left), x, y)
            _paste(sheet, draw, fit_tile(right), x + TILE + inner, y)
            for j, line in enumerate(caption):
                draw.text((x, y + TILE + 6 + j * LINE_H), line, fill="black", font=font)
        path = out_dir / f"{prefix}_{s + 1:02d}.png"
        sheet.save(path)
        paths.append(path)
    return paths
