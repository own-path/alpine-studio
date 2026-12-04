"""Deterministic mask and region helpers for localized Precise Edits.

Ideogram's convention: black pixels are editable, white pixels are protected. Masks are built at
the source's exact size from boxes the critic names, and protected regions are compared after an
edit so a revision that changed what it was told to keep is caught as a regression.
"""

from __future__ import annotations

import io
from collections.abc import Sequence

from PIL import Image, ImageChops, ImageDraw, ImageStat

Box = tuple[int, int, int, int]  # x0, y0, x1, y1 in source pixels


def build_mask(size: tuple[int, int], boxes: Sequence[Box], *, feather: int = 0) -> bytes:
    """A PNG mask: white everywhere (keep), black inside `boxes` (edit)."""
    width, height = size
    if not boxes:
        raise ValueError("a mask needs at least one edit region")
    mask = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(mask)
    for x0, y0, x1, y1 in boxes:
        x0, x1 = sorted((max(0, x0), min(width, x1)))
        y0, y1 = sorted((max(0, y0), min(height, y1)))
        if x1 - x0 < 8 or y1 - y0 < 8:
            raise ValueError(f"edit region {(x0, y0, x1, y1)} is too small")
        draw.rectangle((x0 - feather, y0 - feather, x1 + feather, y1 + feather), fill=0)
    out = io.BytesIO()
    mask.save(out, format="PNG")
    return out.getvalue()


def boxes_from_fractions(size: tuple[int, int], regions: Sequence[Sequence[float]]) -> list[Box]:
    """Critic regions arrive as fractions [x0, y0, x1, y1] of the frame; convert to pixels."""
    width, height = size
    boxes: list[Box] = []
    for region in regions:
        if len(region) != 4 or not all(0.0 <= v <= 1.0 for v in region):
            raise ValueError(f"region {list(region)} must be four fractions between 0 and 1")
        x0, y0, x1, y1 = region
        boxes.append((round(x0 * width), round(y0 * height), round(x1 * width), round(y1 * height)))
    return boxes


def mask_report(data: bytes) -> dict[str, float]:
    with Image.open(io.BytesIO(data)) as image:
        gray = image.convert("L")
        total = gray.width * gray.height
        hist = gray.point(lambda v: 255 if v >= 128 else 0).histogram()
    black = hist[0] / total
    return {"black_fraction": round(black, 6), "white_fraction": round(1 - black, 6)}


def protected_drift(before: bytes, after: bytes, mask: bytes) -> float:
    """Mean absolute per-channel change (0-255) inside the protected (white) area.

    A low value means the edit respected the mask; it says nothing about whether the edited area
    is correct, so it is a regression signal only, never evidence of product fidelity. Threshold
    rationale: Precise Edit copies unchanged pixels exactly, so drift above ~4/255 (beyond JPEG/WEBP
    re-encoding noise) means protected content moved.
    """
    with Image.open(io.BytesIO(before)) as a, Image.open(io.BytesIO(after)) as b, Image.open(
        io.BytesIO(mask)
    ) as m:
        if a.size != b.size or a.size != m.size:
            raise ValueError("before, after and mask must share dimensions")
        diff = ImageChops.difference(a.convert("RGB"), b.convert("RGB")).convert("L")
        keep = m.convert("L").point(lambda v: 255 if v >= 128 else 0)
        stat = ImageStat.Stat(diff, mask=keep)
        return round(stat.mean[0], 3)


DRIFT_THRESHOLD = 4.0
