"""Product Intelligence: the structured profile of the exact garment and its Fidelity Contract.

Profiles are evidence-backed. Every attribute carries the references that show it and a status;
anything not shown by evidence is `unknown`, never invented. The contract classifies attributes as
critical, important or flexible and is consumed by the compiler (what must be preserved), the
critic (what must be checked) and the approval gate (what blocks delivery).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

Priority = Literal["critical", "important", "flexible", "unknown"]
Verification = Literal["verified", "documented", "observed", "unknown"]


class ProductReference(BaseModel):
    reference_id: str
    role: Literal[
        "product_front", "product_rear", "product_side", "product_detail", "logo_detail",
        "material_detail", "hood_detail", "on_model", "flat",
    ]
    source_url: str
    local_path: str | None = None  # git-ignored cache; third-party imagery is never committed
    shows: list[str] = Field(default_factory=list)  # attribute ids this reference proves
    retrieved: str


class Attribute(BaseModel):
    attribute_id: str
    label: str
    value: str
    priority: Priority
    status: Verification
    evidence: list[str] = Field(default_factory=list)  # reference ids or source ids
    check: str = ""  # what the critic must confirm in a photograph
    prompt_clause: str = ""  # how the compiler states it to the image model


class ProductProfile(BaseModel):
    product_id: str
    version: str
    name: str
    brand: str = "Arc'teryx"
    model_number: str | None = None
    sku: str | None = None
    family: str
    category: str
    colourway: str
    source_url: str
    fit: str
    materials: list[str]
    weight: str | None = None
    attributes: list[Attribute]
    references: list[ProductReference]
    unknowns: list[str] = Field(default_factory=list)

    def by_priority(self, *priorities: Priority) -> list[Attribute]:
        return [a for a in self.attributes if a.priority in priorities]

    def attribute(self, attribute_id: str) -> Attribute:
        for a in self.attributes:
            if a.attribute_id == attribute_id:
                return a
        raise KeyError(attribute_id)

    def references_for(self, *roles: str) -> list[ProductReference]:
        return [r for r in self.references if r.role in roles]

    def contract(self) -> FidelityContract:
        return FidelityContract.from_profile(self)


class FidelityContract(BaseModel):
    product_id: str
    product_version: str
    critical: list[Attribute]
    important: list[Attribute]
    flexible: list[Attribute]
    unknown: list[str]

    @classmethod
    def from_profile(cls, profile: ProductProfile) -> FidelityContract:
        critical = profile.by_priority("critical")
        for attribute in critical:
            if attribute.status == "unknown" or not attribute.evidence:
                raise ValueError(
                    f"critical attribute {attribute.attribute_id!r} has no product evidence; "
                    "mark it unknown or add a reference"
                )
        return cls(
            product_id=profile.product_id,
            product_version=profile.version,
            critical=critical,
            important=profile.by_priority("important"),
            flexible=profile.by_priority("flexible"),
            unknown=[a.attribute_id for a in profile.by_priority("unknown")] + profile.unknowns,
        )

    def criterion_ids(self) -> list[str]:
        return [a.attribute_id for a in self.critical + self.important]


def load_profile(path: Path) -> ProductProfile:
    return ProductProfile.model_validate(json.loads(path.read_text(encoding="utf-8")))
