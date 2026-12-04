"""Photographic Context Lock: what a precise edit must stay consistent with.

Before any edit, the source image is analysed into lighting, camera, model, garment, environment,
optics and composition. Each characteristic is labelled `measured` (computed from pixels here),
`observed` (the critic can see it), `inferred` (reasoned from cues) or `uncertain`. It is a visual
analysis, not a calibrated scene reconstruction: inferred focal length or camera height is never
presented as EXIF, and scale is never claimed from one image.
"""

from __future__ import annotations

import io
from typing import Literal

from PIL import Image, ImageFilter, ImageStat
from pydantic import BaseModel, Field

Status = Literal["measured", "observed", "inferred", "uncertain"]
SECTIONS = ("lighting", "camera", "model", "garment", "environment", "optics", "composition")


class Characteristic(BaseModel):
    value: str
    status: Status


class PhotographicContext(BaseModel):
    asset_id: str
    lighting: dict[str, Characteristic] = Field(default_factory=dict)
    camera: dict[str, Characteristic] = Field(default_factory=dict)
    model: dict[str, Characteristic] = Field(default_factory=dict)
    garment: dict[str, Characteristic] = Field(default_factory=dict)
    environment: dict[str, Characteristic] = Field(default_factory=dict)
    optics: dict[str, Characteristic] = Field(default_factory=dict)
    composition: dict[str, Characteristic] = Field(default_factory=dict)

    def merged(self, measured: PhotographicContext) -> PhotographicContext:
        """The critic's analysis with pixel measurements added; measurements win on conflict."""
        data = self.model_dump()
        for section in SECTIONS:
            data[section].update(measured.model_dump()[section])
        return PhotographicContext.model_validate(data)

    def uncertain(self) -> list[str]:
        return [
            f"{section}.{key}"
            for section in SECTIONS
            for key, c in getattr(self, section).items()
            if c.status == "uncertain"
        ]

    def clauses(self, *sections: str) -> list[str]:
        """Phrases for an edit prompt, from observed, measured or inferred characteristics only."""
        out = []
        for section in sections or SECTIONS:
            for key, c in getattr(self, section).items():
                if c.status != "uncertain":
                    out.append(f"{key.replace('_', ' ')}: {c.value}")
        return out


def measure_context(asset_id: str, data: bytes) -> PhotographicContext:
    """Pixel facts: exposure, dynamic range, colour balance, sharpness, framing."""
    with Image.open(io.BytesIO(data)) as image:
        rgb = image.convert("RGB")
        w, h = rgb.size
        small = rgb.resize((max(1, w // 4), max(1, h // 4)))
        grey = small.convert("L")
        stat = ImageStat.Stat(grey)
        hist = grey.histogram()
        total = sum(hist) or 1
        low = sum(hist[:8]) / total
        high = sum(hist[248:]) / total
        r, g, b = ImageStat.Stat(small).mean
        edges = ImageStat.Stat(grey.filter(ImageFilter.FIND_EDGES)).mean[0]
    balance = "warm" if r > b * 1.06 else "cool" if b > r * 1.06 else "neutral"
    m = lambda value: Characteristic(value=value, status="measured")  # noqa: E731
    return PhotographicContext(
        asset_id=asset_id,
        lighting={
            "exposure": m(f"mean luminance {stat.mean[0]:.0f}/255"),
            "dynamic_range": m(f"{low:.1%} near black, {high:.1%} near white"),
            "colour_balance": m(f"{balance} (mean RGB {r:.0f}, {g:.0f}, {b:.0f})"),
        },
        optics={"edge_energy": m(f"{edges:.1f} (higher is crisper; compare before and after an edit)")},
        composition={"frame": m(f"{w}x{h}, aspect {w / h:.3f}")},
    )
