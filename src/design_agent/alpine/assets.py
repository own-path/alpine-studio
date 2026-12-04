"""Immutable assets with lineage. Every generated or revised image is downloaded promptly,
validated from its own bytes (not provider metadata), hashed and recorded with its full
provenance. Records are append-only: an approved asset is never overwritten, and a revision is a
new asset whose `parent` points at its source.
"""

from __future__ import annotations

import hashlib
import io
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from PIL import Image
from pydantic import BaseModel, Field

from design_agent.alpine.policy import is_four_k

AssetKind = Literal[
    "brand_reference",
    "product_reference",
    "model_reference",
    "candidate",
    "revision",
    "mask",
    "export",
]
Approval = Literal["pending", "approved", "rejected", "quarantined"]
FORMATS = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}


class ImageFacts(BaseModel):
    width: int
    height: int
    media_type: str
    sha256: str
    bytes: int


class AssetRecord(BaseModel):
    asset_id: str
    kind: AssetKind
    path: str
    facts: ImageFacts
    campaign_id: str | None = None
    parent: str | None = None
    product_id: str | None = None
    product_version: str | None = None
    model_identity: str | None = None
    model_version: str | None = None
    knowledge_version: str | None = None
    creative_direction: str | None = None
    endpoint: str | None = None
    ideogram_model: str | None = None
    quality: str | None = None
    generation_id: str | None = None
    prompt: str | None = None
    returned_prompt: str | None = None
    references: list[dict[str, str]] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)
    seed: int | None = None
    cost_usd: float | None = None
    native_4k: bool = False
    approval: Approval = "pending"
    notes: list[str] = Field(default_factory=list)
    evaluations: list[str] = Field(default_factory=list)
    created: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


def inspect_bytes(data: bytes) -> ImageFacts:
    """Facts measured from the bytes themselves. Raises ValueError for anything not a real image."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
            fmt = image.format or ""
    except Exception as error:  # PIL raises many types for corrupt input
        raise ValueError(f"not a valid image: {error}") from None
    if fmt not in FORMATS:
        raise ValueError(f"unsupported image format {fmt!r}")
    return ImageFacts(
        width=width,
        height=height,
        media_type=FORMATS[fmt],
        sha256=hashlib.sha256(data).hexdigest(),
        bytes=len(data),
    )


class AssetStore:
    """A campaign's asset folder: files under `files/`, records in `manifest.jsonl`."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.files = root / "files"
        self.manifest = root / "manifest.jsonl"
        self.files.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def records(self) -> dict[str, AssetRecord]:
        found: dict[str, AssetRecord] = {}
        if self.manifest.exists():
            for line in self.manifest.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    record = AssetRecord.model_validate_json(line)
                    found[record.asset_id] = record  # later lines update status, never bytes
        return found

    def get(self, asset_id: str) -> AssetRecord:
        try:
            return self.records()[asset_id]
        except KeyError:
            raise KeyError(f"unknown asset {asset_id!r}") from None

    def add(self, data: bytes, *, kind: AssetKind, require_4k: bool = False, **meta: Any) -> AssetRecord:
        facts = inspect_bytes(data)
        native = is_four_k(facts.width, facts.height)
        asset_id = f"{kind[:3]}-{facts.sha256[:12]}"
        with self._lock:
            existing = self.records().get(asset_id)
            if existing is not None:
                return existing
            ext = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}[facts.media_type]
            path = self.files / f"{asset_id}{ext}"
            path.write_bytes(data)
            record = AssetRecord(
                asset_id=asset_id,
                kind=kind,
                path=str(path.relative_to(self.root)),
                facts=facts,
                native_4k=native,
                **meta,
            )
            if require_4k and not native:
                record.approval = "quarantined"
                record.notes.append(
                    f"quarantined: {facts.width}x{facts.height} is below the native 4K contract"
                )
            self._append(record)
            return record

    def update(self, asset_id: str, **changes: Any) -> AssetRecord:
        with self._lock:
            record = self.get(asset_id)
            if record.approval == "approved" and changes.get("approval") not in (None, "approved"):
                raise ValueError(f"{asset_id} is approved; approvals are never revoked in place")
            updated = record.model_copy(update=changes)
            self._append(updated)
            return updated

    def lineage(self, asset_id: str) -> list[AssetRecord]:
        records = self.records()
        chain: list[AssetRecord] = []
        current: str | None = asset_id
        while current is not None and current in records and len(chain) < 64:
            chain.append(records[current])
            current = records[current].parent
        return chain

    def path_of(self, asset_id: str) -> Path:
        return self.root / self.get(asset_id).path

    def _append(self, record: AssetRecord) -> None:
        with self.manifest.open("a", encoding="utf-8") as handle:
            handle.write(record.model_dump_json() + "\n")


def dump(records: dict[str, AssetRecord]) -> str:
    return json.dumps([r.model_dump() for r in records.values()], indent=2)
