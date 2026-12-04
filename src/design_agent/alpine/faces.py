"""Face-free validation: a local detector as supporting evidence, the critic as the judge.

The local check uses OpenCV's bundled Haar cascades (frontal and profile, mirrored for the other
profile) when the optional `vision` extra is installed; nothing leaves the host and no face is
ever recognised or identified, only detected. Zero detections never proves an image is face-free
(small, partial, turned and reflected faces are missed), and textured rock can produce false hits,
so the decision combines both sources:

- critic FAIL                         -> FAIL (critical, never downgraded)
- critic UNCERTAIN                    -> UNCERTAIN (blocks automatic approval)
- critic PASS, detector found regions -> UNCERTAIN until the critic re-inspects those crops
- critic PASS, detector clean         -> PASS
- critic PASS, detector unavailable   -> PASS, recorded as critic-only evidence

Blurring, pixelating or boxing a face is never a fix: the asset is reframed, re-posed or
regenerated, then validated again. The check runs on every candidate, every revision and the
exported file itself.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

from PIL import Image

from design_agent.alpine.evaluation import Finding

MAX_SIDE = 1600  # detection runs on a downscaled copy; small faces are the critic's job at native crops


@dataclass
class FaceScan:
    available: bool
    detector: str
    boxes: list[tuple[float, float, float, float]] = field(default_factory=list)  # normalized x0,y0,x1,y1

    @property
    def hits(self) -> int:
        return len(self.boxes)


def scan_faces(data: bytes) -> FaceScan:
    try:
        import cv2
        import numpy as np
    except ImportError:
        return FaceScan(False, "unavailable (install the vision extra for a local check)")
    if not hasattr(cv2, "CascadeClassifier"):
        return FaceScan(False, "unavailable (this OpenCV build has no cascade classifier)")
    with Image.open(io.BytesIO(data)) as image:
        grey = image.convert("L")
        scale = min(1.0, MAX_SIDE / max(grey.size))
        if scale < 1.0:
            grey = grey.resize((int(grey.width * scale), int(grey.height * scale)))
        pixels = np.asarray(grey)
    h, w = pixels.shape
    root = cv2.data.haarcascades
    found: list[tuple[float, float, float, float]] = []
    for name, flip in (
        ("haarcascade_frontalface_default.xml", False),
        ("haarcascade_profileface.xml", False),
        ("haarcascade_profileface.xml", True),
    ):
        cascade = cv2.CascadeClassifier(root + name)
        source = pixels[:, ::-1] if flip else pixels
        for x, y, bw, bh in cascade.detectMultiScale(source, 1.1, 5, minSize=(24, 24)):
            x0 = (w - x - bw) if flip else x
            found.append((x0 / w, y / h, (x0 + bw) / w, (y + bh) / h))
    return FaceScan(True, f"opencv-haar {cv2.__version__}", _merge(found))


def _merge(boxes: list[tuple[float, float, float, float]]) -> list[tuple[float, float, float, float]]:
    kept: list[tuple[float, float, float, float]] = []
    for box in sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True):
        if not any(_overlap(box, k) > 0.3 for k in kept):
            kept.append(box)
    return kept


def _overlap(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def face_gate(critic: Finding | None, scan: FaceScan) -> Finding:
    """Combine the critic's face-free verdict with the local scan into the gate's finding."""
    boxes = ", ".join("[" + ", ".join(f"{v:.2f}" for v in b) + "]" for b in scan.boxes)
    local = (
        f"local detector ({scan.detector}): {scan.hits} face-like region(s) {boxes}".strip()
        if scan.available
        else f"local detector {scan.detector}"
    )
    if critic is None:
        return Finding(
            id="face-free", gate="face_free", artifact="visible_face", verdict="UNCERTAIN", severity="critical",
            observation=f"no critic inspection recorded; {local}", source="measurement",
            recommended_operation="human_review",
        )
    if critic.verdict in ("FAIL", "UNCERTAIN"):
        return critic.model_copy(update={
            "gate": "face_free", "severity": "critical",
            "observation": f"{critic.observation}; {local}",
            "recommended_operation": critic.recommended_operation if critic.verdict == "FAIL" else "human_review",
        })
    if scan.available and scan.hits:
        return critic.model_copy(update={
            "gate": "face_free", "verdict": "UNCERTAIN", "severity": "critical",
            "observation": f"critic saw no face, but {local}; inspect those regions at native resolution",
            "recommended_operation": "human_review",
            "box": scan.boxes[0],
        })
    return critic.model_copy(update={"gate": "face_free", "observation": f"{critic.observation}; {local}"})
