"""Reference and prompt compiler: turns a creative direction and the Fidelity Contract into one
Ideogram 4.6 request.

The creative director decides *what* the picture is; the compiler decides *how* it is asked for,
in a fixed order, so every request states the same facts the same way:

1. reference roles, in upload order (the identity reference first, so it is the edit base);
2. the shot type, the creative direction and its face-free strategy (always positive framing);
3. the product clauses, critical first, stated as preservation;
4. styling, environment, light and camera;
5. exclusions (no extra pockets, logos or text; no real person).

The compiler never sets quality, resolution or the model: `policy.ProductionPolicy` writes those.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from design_agent.alpine.policy import MAX_SOURCE_IMAGES, size_for
from design_agent.alpine.product import FidelityContract

ShotType = Literal["ecommerce", "in_situ", "editorial"]
RefRole = Literal["model_identity", "product_front", "product_rear", "product_detail", "style"]
FaceFreeStrategy = Literal["neck_down", "rear_facing", "over_shoulder_behind", "head_turned_away", "product_detail"]

#: Positive framing for each face-free strategy. Every generation prompt carries one.
FACE_FREE: dict[str, str] = {
    "neck_down": "Frame the model from just below the chin down to the required lower boundary, keeping the "
    "entire garment visible; the top edge of the frame crosses the neck below the jaw.",
    "rear_facing": "Photograph the model from behind, with the back of the head oriented away from the camera.",
    "over_shoulder_behind": "Photograph from behind and to one side, over the shoulder, with the head turned fully "
    "away from the camera so only the back of the head and hair are visible.",
    "head_turned_away": "The model's head is turned fully away from the camera, toward the scene; only the back "
    "and side of the hair are visible.",
    "product_detail": "A close product-detail frame of the torso and garment; the head is outside the frame.",
}
FACE_FREE_TAIL = "No human facial features are visible anywhere in the image, including background figures and reflections."
#: Words in a brief that ask for a visible face. Such a brief is refused, not silently rewritten.
FACE_WORDS = ("face", "smile", "smiling", "eyes", "gaze at the camera", "looking at the camera", "portrait",
              "expression", "headshot")

#: Upload order. The identity reference leads because Ideogram treats images[0] as the base.
ROLE_ORDER: tuple[RefRole, ...] = (
    "model_identity",
    "product_front",
    "product_rear",
    "product_detail",
    "style",
)

DEFAULT_ASPECT: dict[ShotType, str] = {"ecommerce": "4:5", "in_situ": "3:2", "editorial": "4:5"}

EXCLUSIONS = (
    "No extra pockets, chest pockets, logos or text beyond those listed. No watermark. "
    "The person is the synthetic model in the first image, not any real person. The hardshell is matte, "
    "slightly crisp nylon that folds at the elbows and hangs with gravity."
)


@dataclass(frozen=True)
class Reference:
    role: RefRole
    path: str  # host path or sandbox path; the tool layer reads the bytes
    asset_id: str | None = None


@dataclass(frozen=True)
class Direction:
    shot: ShotType
    concept_id: str
    scene: str  # environment, action and pose, written by the creative director
    styling: str = ""
    light: str = ""
    camera: str = ""
    aspect: str | None = None
    face_free: FaceFreeStrategy = "neck_down"


class FaceRequested(ValueError):
    """The brief asks for a visible face, which the studio never makes."""


def check_face_free_brief(*texts: str) -> None:
    import re

    joined = " ".join(texts).lower()
    for word in FACE_WORDS:
        if re.search(rf"(?<![a-z]){re.escape(word)}(?![a-z])", joined) and not re.search(
            rf"no (visible )?(human )?{re.escape(word)}", joined
        ):
            raise FaceRequested(
                f"the brief mentions {word!r}: every image is face-free. Choose a face-free strategy "
                "(neck_down, rear_facing, over_shoulder_behind, head_turned_away, product_detail) instead."
            )


@dataclass
class GenerationSpec:
    """Everything one request needs, with its provenance. Serialisable into the asset record."""

    prompt: str
    references: list[Reference]
    size: str
    shot: ShotType
    concept_id: str
    product_id: str
    product_version: str
    clauses: list[str] = field(default_factory=list)


def order_references(references: list[Reference]) -> list[Reference]:
    """Sort by role and cap at the generate endpoint's five images. Identity is required."""
    ranked = sorted(references, key=lambda r: ROLE_ORDER.index(r.role))
    if not ranked or ranked[0].role != "model_identity":
        raise ValueError("every generation needs the approved face-free body reference first")
    return ranked[:MAX_SOURCE_IMAGES]


def compile_spec(direction: Direction, contract: FidelityContract, references: list[Reference]) -> GenerationSpec:
    check_face_free_brief(direction.scene, direction.styling, direction.camera)
    ordered = order_references(references)
    roles = ", ".join(f"image {i + 1} is the {r.role.replace('_', ' ')}" for i, r in enumerate(ordered))
    clauses = [a.prompt_clause or f"{a.label}: {a.value}" for a in contract.critical]
    clauses += [a.prompt_clause or f"{a.label}: {a.value}" for a in contract.important]
    parts = [
        f"{direction.shot.replace('_', ' ').capitalize()} photograph. Reference images: {roles}.",
        "Keep the synthetic model's body from the first image: build, shoulder width, limb proportions, "
        "skin tone and hands.",
        "Dress him in the exact jacket shown in the product references and preserve it exactly: "
        + "; ".join(clauses)
        + ".",
        direction.scene,
        direction.styling,
        direction.light,
        direction.camera,
        FACE_FREE[direction.face_free],
        FACE_FREE_TAIL,
        EXCLUSIONS,
    ]
    prompt = " ".join(p.strip() for p in parts if p and p.strip())
    return GenerationSpec(
        prompt=prompt,
        references=ordered,
        size=size_for(direction.aspect or DEFAULT_ASPECT[direction.shot]),
        shot=direction.shot,
        concept_id=direction.concept_id,
        product_id=contract.product_id,
        product_version=contract.product_version,
        clauses=clauses,
    )
