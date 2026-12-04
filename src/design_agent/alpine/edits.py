"""Edit Intent: the preservation contract for one precise edit, and its compiled instruction.

Every edit states what must change, what may change as a physical consequence (local shadows,
highlights, nearby fabric curvature) and what must stay. The same intent drives the prompt, the
mask, the post-edit regression check and the critic's re-evaluation, so "unintended change" has a
precise meaning: a change outside `required_changes` and `allowed_secondary_changes`.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from design_agent.alpine.artifacts import Severity
from design_agent.alpine.context import PhotographicContext

#: Always preserved, whatever the edit: the photograph's identity and the face-free rule.
BASE_PRESERVE = (
    "camera perspective",
    "lighting direction",
    "shadow softness",
    "depth of field",
    "image grain",
    "model proportions and posture",
    "face-free composition",
)


class Defect(BaseModel):
    category: str
    description: str
    severity: Severity
    artifact: str | None = None


class EditIntent(BaseModel):
    operation: Literal["precise_edit"] = "precise_edit"
    source_asset_id: str
    defect: Defect
    target_region: str
    box: tuple[float, float, float, float] | None = None  # normalized; masks only when reliable
    required_changes: list[str]
    preserve: list[str] = Field(default_factory=list)
    allowed_secondary_changes: list[str] = Field(default_factory=list)
    reference_asset_ids: list[str] = Field(default_factory=list)
    candidate_count: int = 1

    @field_validator("required_changes")
    @classmethod
    def _something_changes(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("an edit must name at least one required change")
        return value

    @field_validator("box")
    @classmethod
    def _valid_box(cls, box: tuple[float, float, float, float] | None) -> tuple[float, float, float, float] | None:
        if box is not None:
            x0, y0, x1, y1 = box
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise ValueError("box must be normalized [x0, y0, x1, y1]")
            if (x1 - x0) * (y1 - y0) > 0.6:
                raise ValueError("box covers most of the frame: that is a regeneration, not a precise edit")
        return box

    @property
    def all_preserved(self) -> list[str]:
        seen: list[str] = []
        for item in [*self.preserve, *BASE_PRESERVE]:
            if item not in seen:
                seen.append(item)
        return seen


#: Physical adaptation the instruction asks for, by defect category.
ADAPTATION = {
    "product_fidelity": "Adapt it to the existing surface curvature, fabric folds, garment tension, camera "
    "perspective and directional lighting so it reads as part of the original photograph; never a flat paste.",
    "human_realism": "Keep the anatomical structure, natural variation, lighting direction, shadows and focus "
    "of the surrounding area.",
    "physical_realism": "Make it agree with the existing primary light direction, surface geometry and ambient "
    "illumination.",
    "photographic_realism": "Match the surrounding grain, sharpness, noise and colour treatment so the edited "
    "area is neither sharper nor smoother than its neighbours.",
    "brand_alignment": "Keep scene-dependent shading, highlights and contact shadows rather than a flat fill.",
    "environmental_realism": "Keep the terrain geometry, weather and atmospheric depth consistent.",
    "face_free": "Change the composition naturally (crop, viewpoint or head orientation); never blur, box or "
    "erase facial features.",
}


def compile_edit_prompt(intent: EditIntent, context: PhotographicContext | None) -> str:
    gate_key = {
        "product": "product_fidelity", "anatomy": "human_realism", "lighting": "physical_realism",
        "fabric": "physical_realism", "geometry": "physical_realism", "texture": "photographic_realism",
        "optical": "photographic_realism", "editing": "photographic_realism", "face": "face_free",
        "environment": "environmental_realism", "semantic": "brand_alignment",
    }.get(intent.defect.category, intent.defect.category)
    parts = [
        f"Correct only the {intent.target_region}: {'; '.join(intent.required_changes)}.",
        f"The defect: {intent.defect.description}.",
        ADAPTATION.get(gate_key, ""),
    ]
    if intent.reference_asset_ids:
        parts.append("Match the supplied reference image(s) for the corrected detail.")
    if context is not None:
        lock = context.clauses("lighting", "camera", "optics")[:6]
        material = context.clauses("garment")[:3]
        if lock:
            parts.append("Existing photograph: " + "; ".join(lock) + ".")
        if material:
            parts.append("Material: " + "; ".join(material) + ".")
    if intent.allowed_secondary_changes:
        parts.append("Only these local consequences may also change: " + "; ".join(intent.allowed_secondary_changes) + ".")
    parts.append("Keep unchanged: " + ", ".join(intent.all_preserved) + ".")
    parts.append("No human facial features may appear anywhere.")
    return " ".join(p for p in parts if p)
