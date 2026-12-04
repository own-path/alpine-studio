"""Knowledge Factory retrieval: brand facts with provenance, by topic and keyword.

Every entry in `brands/<brand>/knowledge/*.json` carries a status (verified, documented, observed,
inferred) and the source ids it rests on. Retrieval returns entries with their sources so the
agent can cite them, and never paraphrases them into new facts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _entries(document: Any) -> list[dict[str, Any]]:
    """Every dict that looks like a knowledge entry (has a statement-like field)."""
    found: list[dict[str, Any]] = []
    if isinstance(document, dict):
        if any(k in document for k in ("fact", "guidance", "statement", "rule", "summary")):
            found.append(document)
        for value in document.values():
            found += _entries(value)
    elif isinstance(document, list):
        for value in document:
            found += _entries(value)
    return found


class Knowledge:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.evidence = self._load("evidence.json")
        self.version = str(self.evidence.get("knowledge_version", "unversioned"))

    def _load(self, name: str) -> dict[str, Any]:
        path = self.root / "knowledge" / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def topics(self) -> list[str]:
        return sorted(p.stem for p in (self.root / "knowledge").glob("*.json") if p.stem != "evidence")

    def sources(self) -> dict[str, Any]:
        return {s.get("source_id", ""): s for s in self.evidence.get("sources", [])}

    def retrieve(self, query: str, topic: str | None = None, limit: int = 12) -> list[dict[str, Any]]:
        words = [w for w in query.lower().split() if len(w) > 2]
        hits: list[tuple[int, dict[str, Any]]] = []
        for name in [topic] if topic else self.topics():
            for entry in _entries(self._load(f"{name}.json")):
                text = json.dumps(entry).lower()
                score = sum(text.count(w) for w in words) if words else 1
                if score:
                    hits.append((score, {"topic": name, **entry}))
        hits.sort(key=lambda h: -h[0])
        return [entry for _, entry in hits[:limit]]
