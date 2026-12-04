"""The generative artifact taxonomy shared by the critic and the revision planner.

Artifacts are observable defects, not a guess at an image's origin: there is deliberately no
"AI detection score". Each artifact type names the quality gate it belongs to, its default
severity, and the smallest operation that usually repairs it. The critic may raise or lower a
severity with a reason, except that a visible face is always critical.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Gate = Literal[
    "technical_compliance",
    "face_free",
    "product_fidelity",
    "human_realism",
    "physical_realism",
    "photographic_realism",
    "environmental_realism",
    "brand_alignment",
]
GATES: tuple[Gate, ...] = (
    "technical_compliance",
    "face_free",
    "product_fidelity",
    "human_realism",
    "physical_realism",
    "photographic_realism",
    "environmental_realism",
    "brand_alignment",
)
Severity = Literal["critical", "major", "minor"]
Operation = Literal["precise_edit", "reframe", "regenerate", "human_review", "none"]


@dataclass(frozen=True)
class ArtifactType:
    category: str
    gate: Gate
    severity: Severity
    operation: Operation


def _types(category: str, gate: Gate, severity: Severity, operation: Operation, *names: str) -> dict[str, ArtifactType]:
    return {name: ArtifactType(category, gate, severity, operation) for name in names}


TAXONOMY: dict[str, ArtifactType] = {
    **_types("anatomy", "human_realism", "critical", "precise_edit",
             "extra_digits", "fused_digits", "missing_digits_unoccluded"),
    **_types("anatomy", "human_realism", "critical", "regenerate",
             "duplicated_limbs", "impossible_joints", "disconnected_anatomy", "collapsed_body"),
    **_types("anatomy", "human_realism", "major", "precise_edit", "unnatural_posture", "body_intersection"),
    **_types("texture", "photographic_realism", "major", "precise_edit",
             "waxy_skin", "plastic_fabric", "repetitive_texture", "melted_texture",
             "texture_discontinuity", "artificial_noise"),
    **_types("geometry", "physical_realism", "major", "precise_edit",
             "floating_object", "impossible_intersection", "warped_equipment", "inconsistent_scale"),
    **_types("geometry", "physical_realism", "critical", "regenerate", "incorrect_perspective", "collapsed_geometry"),
    **_types("product", "product_fidelity", "critical", "precise_edit",
             "invented_pocket", "incorrect_seams", "broken_zipper", "duplicated_zipper",
             "distorted_logo", "incorrect_typography", "inconsistent_construction", "wrong_colourway",
             "extra_component", "missing_functional_detail"),
    **_types("product", "product_fidelity", "critical", "regenerate", "wrong_silhouette"),
    **_types("lighting", "physical_realism", "major", "precise_edit",
             "inconsistent_shadows", "incorrect_reflections", "missing_contact_shadow",
             "unnatural_highlights", "lighting_discontinuity"),
    **_types("lighting", "physical_realism", "critical", "regenerate", "globally_incoherent_lighting"),
    **_types("fabric", "physical_realism", "major", "precise_edit",
             "floating_fabric", "impossible_folds", "fabric_penetrates_body", "wrong_material_response",
             "impossible_hood_geometry"),
    **_types("optical", "photographic_realism", "major", "precise_edit",
             "artificial_blur", "excessive_sharpness", "oversmoothing", "edge_halos",
             "inconsistent_depth_of_field", "overprocessed_hdr"),
    **_types("environment", "environmental_realism", "major", "precise_edit",
             "repeated_objects", "unnatural_terrain", "inconsistent_weather", "implausible_reflection",
             "floating_feet", "disconnected_background"),
    **_types("editing", "photographic_realism", "major", "precise_edit",
             "visible_mask_boundary", "edit_seam", "local_colour_mismatch", "unintended_geometry_change"),
    **_types("editing", "photographic_realism", "critical", "regenerate", "protected_region_regression"),
    **_types("semantic", "brand_alignment", "critical", "precise_edit",
             "nonsensical_lettering", "unexpected_watermark", "invented_logo"),
    **_types("semantic", "physical_realism", "major", "precise_edit",
             "duplicate_accessory", "functionless_object", "impossible_interaction"),
    **_types("face", "face_free", "critical", "reframe",
             "visible_face", "partial_face", "background_face", "reflected_face", "featureless_face"),
}


def lookup(artifact: str) -> ArtifactType | None:
    return TAXONOMY.get(artifact)
