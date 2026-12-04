"""Post-edit regression evidence, and multi-scale inspection crops.

Comparisons are supporting evidence for the critic, not verdicts: pixel similarity does not prove
perceptual or semantic consistency, and the thresholds below are starting points to calibrate on
real edits, documented as such. Protected regions (outside the edit box) are held to a strict
standard; the edit box itself is expected to change.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

from PIL import Image, ImageChops, ImageFilter, ImageStat

#: Starting points, not calibrated constants: mean absolute difference (0-255) outside the edit
#: region that warrants a closer look, and edge-energy ratio change that suggests smoothing or
#: oversharpening inside it.
PROTECTED_MAD_REVIEW = 6.0
EDGE_RATIO_REVIEW = 0.25
WORK_SIDE = 1024

Box = tuple[float, float, float, float]


def _load(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data)) as image:
        return image.convert("RGB")


def _px(box: Box, size: tuple[int, int]) -> tuple[int, int, int, int]:
    w, h = size
    return int(box[0] * w), int(box[1] * h), max(int(box[2] * w), int(box[0] * w) + 1), max(int(box[3] * h), int(box[1] * h) + 1)


@dataclass
class RegressionReport:
    same_size: bool
    protected_mad: float | None
    edit_mad: float | None
    edge_ratio: float | None
    colour_shift: float | None
    notes: list[str] = field(default_factory=list)

    @property
    def needs_review(self) -> bool:
        return bool(self.notes)

    def as_dict(self) -> dict[str, object]:
        return {
            "same_size": self.same_size, "protected_mad": self.protected_mad, "edit_mad": self.edit_mad,
            "edge_ratio": self.edge_ratio, "colour_shift": self.colour_shift, "notes": self.notes,
            "caveat": "supporting evidence only; thresholds are uncalibrated starting points",
        }


def compare(before: bytes, after: bytes, edit_box: Box | None) -> RegressionReport:
    a, b = _load(before), _load(after)
    if a.size != b.size:
        return RegressionReport(False, None, None, None, None, [f"size changed {a.size} -> {b.size}"])
    scale = min(1.0, WORK_SIDE / max(a.size))
    size = (max(1, int(a.width * scale)), max(1, int(a.height * scale)))
    a, b = a.resize(size), b.resize(size)
    diff = ImageChops.difference(a, b).convert("L")
    notes: list[str] = []
    if edit_box is None:
        whole = ImageStat.Stat(diff).mean[0]
        return RegressionReport(True, None, round(whole, 2), None, None,
                                ["no edit region given: the whole frame may have changed"] if whole > PROTECTED_MAD_REVIEW else [])
    x0, y0, x1, y1 = _px(edit_box, size)
    mask = Image.new("L", size, 255)
    mask.paste(0, (x0, y0, x1, y1))
    protected = ImageStat.Stat(diff, mask).mean[0]
    inside = ImageStat.Stat(diff.crop((x0, y0, x1, y1))).mean[0]
    ea = ImageStat.Stat(a.crop((x0, y0, x1, y1)).convert("L").filter(ImageFilter.FIND_EDGES)).mean[0]
    eb = ImageStat.Stat(b.crop((x0, y0, x1, y1)).convert("L").filter(ImageFilter.FIND_EDGES)).mean[0]
    ratio = (eb - ea) / ea if ea else 0.0
    ma = ImageStat.Stat(a, mask).mean
    mb = ImageStat.Stat(b, mask).mean
    shift = sum((p - q) ** 2 for p, q in zip(ma, mb, strict=True)) ** 0.5
    if protected > PROTECTED_MAD_REVIEW:
        notes.append(f"protected regions changed (mean abs diff {protected:.1f}): check for regression")
    if abs(ratio) > EDGE_RATIO_REVIEW:
        notes.append(f"edit region {'sharper' if ratio > 0 else 'smoother'} than before by {abs(ratio):.0%}")
    if shift > 8:
        notes.append(f"colour outside the edit shifted by {shift:.1f}")
    return RegressionReport(True, round(protected, 2), round(inside, 2), round(ratio, 3), round(shift, 2), notes)


#: Regions to inspect at native resolution, by shot type, as normalized boxes. They are starting
#: points; the critic adds boxes for findings, uncertainty and edit locations.
REGIONS: dict[str, dict[str, Box]] = {
    "ecommerce": {
        "chest_logo_and_zip": (0.30, 0.10, 0.70, 0.40),
        "pocket_zips": (0.25, 0.30, 0.75, 0.55),
        "cuffs_and_hands": (0.15, 0.45, 0.85, 0.65),
        "hem": (0.25, 0.48, 0.75, 0.62),
        "feet_and_contact_shadow": (0.25, 0.85, 0.75, 1.0),
        "top_edge_face_check": (0.25, 0.0, 0.75, 0.12),
    },
    "in_situ": {"subject": (0.25, 0.05, 0.75, 0.95), "ground_contact": (0.2, 0.7, 0.8, 1.0)},
    "editorial": {"subject": (0.3, 0.1, 0.9, 0.95), "head_and_reflections": (0.3, 0.0, 0.9, 0.4)},
}


def crops(data: bytes, regions: dict[str, Box], max_side: int = 1536) -> dict[str, bytes]:
    """Native-resolution crops (downscaled only if a crop exceeds max_side), as JPEG bytes."""
    image = _load(data)
    out: dict[str, bytes] = {}
    for name, box in regions.items():
        crop = image.crop(_px(box, image.size))
        if max(crop.size) > max_side:
            crop.thumbnail((max_side, max_side))
        buffer = io.BytesIO()
        crop.save(buffer, "JPEG", quality=90)
        out[name] = buffer.getvalue()
    return out


def overview(data: bytes, side: int = 1024) -> bytes:
    image = _load(data)
    image.thumbnail((side, side))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=88)
    return buffer.getvalue()
