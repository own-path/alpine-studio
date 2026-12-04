"""Structured evaluation: eight mandatory quality gates, severities, and the code-owned decision.

The independent critic (a vision model, never the one that wrote the prompt) returns findings,
each tied to a gate and, when it is a defect, to an artifact type from `artifacts.TAXONOMY`. Code
adds pixel measurements (dimensions, backdrop colour, local face scan) and decides:

- A gate FAILs on any FAIL finding of critical or major severity, is UNCERTAIN on any unresolved
  UNCERTAIN finding, and PASSes only when it was actually inspected. An uninspected mandatory gate
  is UNCERTAIN, never PASS.
- Gates never average: a high score elsewhere cannot compensate for a failed gate.
- A visible face is always critical. Critical findings block approval; major findings need a
  revision or an explicit person's resolution; minor findings are listed for review.
- Code never approves on its own. The best outcome is `ready_for_human_approval`; a person
  approves, and the export is validated again.

Passing every gate is not proof that an image is a photograph; reports say so.
"""

from __future__ import annotations

import io
from typing import Literal

from PIL import Image
from pydantic import BaseModel, Field, field_validator

from design_agent.alpine.artifacts import GATES, Gate, Operation, Severity, lookup
from design_agent.alpine.product import FidelityContract

Verdict = Literal["PASS", "FAIL", "UNCERTAIN", "NOT_APPLICABLE"]
Source = Literal["critic", "measurement", "person"]
Decision = Literal[
    "ready_for_human_approval", "targeted_revision", "regenerate", "needs_review", "reject"
]
#: Gates that may be NOT_APPLICABLE for a shot (a studio ecommerce frame has no environment).
OPTIONAL_GATES: dict[str, set[Gate]] = {"ecommerce": {"environmental_realism"}}
#: More than this many blocking local fixes accumulate artifacts: regenerate instead.
MAX_LOCAL_FIXES = 3


class Finding(BaseModel):
    id: str
    gate: Gate
    verdict: Verdict
    observation: str
    severity: Severity = "major"
    artifact: str | None = None  # an artifacts.TAXONOMY key when the finding is a defect
    region: str = ""
    box: tuple[float, float, float, float] | None = None  # normalized x0,y0,x1,y1, only if reliable
    evidence: str = ""  # the reference or knowledge entry the judgement rests on
    recommended_operation: Operation = "none"
    requires_regeneration: bool = False
    preserve: list[str] = Field(default_factory=list)
    source: Source = "critic"

    @field_validator("box")
    @classmethod
    def _valid_box(cls, box: tuple[float, float, float, float] | None) -> tuple[float, float, float, float] | None:
        if box is None:
            return None
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("box must be normalized [x0, y0, x1, y1] with x0 < x1 and y0 < y1")
        return box

    def model_post_init(self, _context: object) -> None:
        kind = lookup(self.artifact) if self.artifact else None
        if kind is not None and self.recommended_operation == "none" and self.verdict == "FAIL":
            self.recommended_operation = kind.operation
        if self.gate == "face_free" and self.verdict != "PASS" and self.verdict != "NOT_APPLICABLE":
            self.severity = "critical"  # no face finding is ever minor or major
        if self.recommended_operation == "regenerate":
            self.requires_regeneration = True

    @property
    def blocking(self) -> bool:
        if self.verdict == "UNCERTAIN":
            return self.severity in ("critical", "major")
        return self.verdict == "FAIL" and self.severity in ("critical", "major")


class Evaluation(BaseModel):
    asset_id: str
    shot: str
    evaluator: str  # who judged it: the critic model's id, or "manual review"; never implied
    findings: list[Finding] = Field(default_factory=list)
    parent: str | None = None  # the source asset when this evaluates a revision

    def gate(self, name: Gate) -> Verdict:
        items = [f for f in self.findings if f.gate == name]
        applicable = [f for f in items if f.verdict != "NOT_APPLICABLE"]
        if any(f.verdict == "FAIL" and f.severity in ("critical", "major") for f in applicable):
            return "FAIL"
        if any(f.verdict == "UNCERTAIN" and f.severity in ("critical", "major") for f in applicable):
            return "UNCERTAIN"
        if applicable:
            return "PASS"
        if items or name in OPTIONAL_GATES.get(self.shot, set()):
            return "NOT_APPLICABLE"
        return "UNCERTAIN"  # a mandatory gate nobody inspected

    @property
    def gates(self) -> dict[str, Verdict]:
        return {name: self.gate(name) for name in GATES}

    @property
    def blocking(self) -> list[Finding]:
        return [f for f in self.findings if f.blocking]

    @property
    def minor(self) -> list[Finding]:
        return [f for f in self.findings if f.verdict == "FAIL" and f.severity == "minor"]

    @property
    def overall(self) -> Verdict:
        gates = self.gates.values()
        if "FAIL" in gates:
            return "FAIL"
        if "UNCERTAIN" in gates:
            return "UNCERTAIN"
        return "PASS"

    def decision(self) -> Decision:
        gates = self.gates
        if gates["technical_compliance"] == "FAIL":
            return "reject"
        failed = [f for f in self.blocking if f.verdict == "FAIL"]
        if failed:
            if any(f.requires_regeneration for f in failed) or len(failed) > MAX_LOCAL_FIXES:
                return "regenerate"
            return "targeted_revision"
        if self.overall != "PASS":
            return "needs_review"
        return "ready_for_human_approval"

    def report(self) -> dict[str, object]:
        return {
            "asset_id": self.asset_id,
            "evaluator": self.evaluator,
            "overall_status": self.overall,
            "quality_gates": self.gates,
            "next_action": self.decision(),
            "findings": [f.model_dump(exclude_none=True) for f in self.findings if f.verdict != "PASS"],
            "note": "Passing these gates does not prove the image was captured by a camera.",
        }


def criteria_for(contract: FidelityContract, shot: str) -> list[dict[str, object]]:
    """The checklist the critic receives: one entry per check, grouped by gate."""
    items: list[dict[str, object]] = [
        {"gate": "product_fidelity", "id": a.attribute_id, "check": a.check or a.value, "severity": "critical"}
        for a in contract.critical
    ]
    items += [
        {"gate": "product_fidelity", "id": a.attribute_id, "check": a.check or a.value, "severity": "major"}
        for a in contract.important
    ]
    items += [
        {"gate": "face_free", "id": "face-free", "severity": "critical",
         "check": "no human face or facial feature anywhere: the model, background figures, reflections, "
                  "screens, and partial features at the frame edge. A featureless or blurred face is a FAIL."},
        {"gate": "human_realism", "id": "anatomy", "severity": "critical",
         "check": "limb count, joints, wrists, hands and visible fingers plausible given occlusion"},
        {"gate": "human_realism", "id": "skin", "severity": "major",
         "check": "visible skin has natural texture and shading, not waxy or plastic"},
        {"gate": "physical_realism", "id": "lighting", "severity": "major",
         "check": "one coherent lighting setup: shadow direction and softness, contact shadows, highlights"},
        {"gate": "physical_realism", "id": "fabric", "severity": "major",
         "check": "the hardshell drapes and folds like a crisp nylon shell on this body and pose"},
        {"gate": "physical_realism", "id": "geometry", "severity": "major",
         "check": "perspective, scale and depth ordering consistent; details follow surface curvature"},
        {"gate": "photographic_realism", "id": "optics", "severity": "major",
         "check": "depth of field, sharpness, noise and grading consistent across the frame; no halos"},
        {"gate": "brand_alignment", "id": "brand", "severity": "major",
         "check": "the shot type's photography language from the Knowledge Factory"},
        {"gate": "technical_compliance", "id": "no-text", "severity": "critical",
         "check": "no invented logos, lettering or watermarks"},
    ]
    if shot == "ecommerce":
        items.append({"gate": "brand_alignment", "id": "backdrop", "severity": "critical",
                      "check": "seamless light warm grey near #E9E4DF (also measured by code)"})
    else:
        items.append({"gate": "environmental_realism", "id": "environment", "severity": "major",
                      "check": "terrain, weather, wind and ground contact consistent with each other and the garment"})
    return items


def mean_colour(data: bytes, box: tuple[float, float, float, float]) -> tuple[int, int, int]:
    """Mean RGB inside a box given as fractions of width and height."""
    with Image.open(io.BytesIO(data)) as image:
        rgb = image.convert("RGB")
        w, h = rgb.size
        crop = rgb.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)))
        r, g, b = crop.resize((1, 1), Image.Resampling.BOX).getpixel((0, 0))  # type: ignore[misc]
        return int(r), int(g), int(b)


def colour_distance(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    return float(sum((x - y) ** 2 for x, y in zip(a, b, strict=True)) ** 0.5)


def hex_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


#: Top corners of a full-body studio frame, which are always backdrop.
BACKDROP_BOXES = ((0.02, 0.02, 0.18, 0.15), (0.82, 0.02, 0.98, 0.15))
BACKDROP_TOLERANCE = 30.0  # RGB distance: visibly the same light warm grey


def measure_backdrop(data: bytes, target: str = "#E9E4DF") -> Finding:
    want = hex_rgb(target)
    seen = [mean_colour(data, box) for box in BACKDROP_BOXES]
    worst = max(colour_distance(c, want) for c in seen)
    mean = tuple(sum(c[i] for c in seen) // len(seen) for i in range(3))
    observed = "#{:02X}{:02X}{:02X}".format(*mean)
    ok = worst <= BACKDROP_TOLERANCE
    return Finding(
        id="backdrop", gate="brand_alignment", verdict="PASS" if ok else "FAIL", severity="critical",
        observation=f"backdrop corners average {observed}, distance {worst:.0f} from {target}",
        source="measurement", region="backdrop",
        recommended_operation="none" if ok else "precise_edit",
        preserve=[] if ok else ["model", "jacket", "lighting direction", "contact shadow", "framing"],
    )


def measure_technical(width: int, height: int, *, native_4k: bool, media_type: str, aspect: str | None) -> Finding:
    problems = []
    if not native_4k:
        problems.append(f"{width}x{height} is below the native 4K contract")
    if media_type not in ("image/png", "image/jpeg", "image/webp"):
        problems.append(f"unsupported file type {media_type}")
    if aspect:
        aw, ah = (int(v) for v in aspect.split(":"))
        if abs(width / height - aw / ah) > 0.02:
            problems.append(f"aspect {width / height:.3f} is not {aspect}")
    return Finding(
        id="technical", gate="technical_compliance", verdict="FAIL" if problems else "PASS",
        severity="critical", source="measurement",
        observation="; ".join(problems) or f"{width}x{height} native 4K, {media_type}",
        recommended_operation="regenerate" if problems else "none",
    )


def best_candidate(evaluations: list[Evaluation]) -> Evaluation | None:
    """Best-known version: fewest failed gates, then fewest blockers, then fewest minor issues."""
    if not evaluations:
        return None
    return sorted(
        evaluations,
        key=lambda e: (
            list(e.gates.values()).count("FAIL"),
            list(e.gates.values()).count("UNCERTAIN"),
            len(e.blocking),
            len(e.minor),
        ),
    )[0]
