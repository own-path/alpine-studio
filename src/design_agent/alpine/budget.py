"""Campaign budget: quoted, reserved, submitted and reconciled spend, with no overdraft.

Prices are never hardcoded: every request is quoted with Ideogram's `dry_run` before it runs and
the quote is reserved here. Parallel submissions cannot exceed what is left because reservation is
atomic under a lock. Quality and resolution are never lowered to fit a budget; the caller explores
less, reuses approved assets, or escalates.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path


class BudgetExceeded(RuntimeError):
    """Not enough budget left for this request. Needs a person to authorize more."""


@dataclass
class Budget:
    limit_usd: float
    reserved: dict[str, float] = field(default_factory=dict)
    submitted: dict[str, float] = field(default_factory=dict)
    reconciled: dict[str, float] = field(default_factory=dict)
    path: Path | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    @property
    def committed(self) -> float:
        spent = {**self.submitted, **self.reconciled}
        return round(sum(self.reserved.values()) + sum(spent.values()), 6)

    @property
    def remaining(self) -> float:
        return round(self.limit_usd - self.committed, 6)

    def reserve(self, key: str, quote_usd: float) -> None:
        with self._lock:
            if key in self.reserved or key in self.submitted or key in self.reconciled:
                return  # idempotent: the same request is reserved once
            if quote_usd > self.remaining + 1e-9:
                raise BudgetExceeded(
                    f"this request is quoted at ${quote_usd:.2f} but ${self.remaining:.2f} is left "
                    f"of ${self.limit_usd:.2f}. Explore less, reuse an approved asset, or ask a "
                    "person to raise the budget."
                )
            self.reserved[key] = quote_usd
            self._save()

    def submit(self, key: str) -> None:
        with self._lock:
            if key in self.reserved:
                self.submitted[key] = self.reserved.pop(key)
                self._save()

    def release(self, key: str) -> None:
        """The provider rejected the request before running it: nothing was billed."""
        with self._lock:
            self.reserved.pop(key, None)
            self._save()

    def reconcile(self, key: str, actual_usd: float) -> None:
        with self._lock:
            self.reserved.pop(key, None)
            self.submitted.pop(key, None)
            self.reconciled[key] = actual_usd
            self._save()

    def summary(self) -> dict[str, float]:
        return {
            "limit_usd": self.limit_usd,
            "reserved_usd": round(sum(self.reserved.values()), 4),
            "submitted_usd": round(sum(self.submitted.values()), 4),
            "reconciled_usd": round(sum(self.reconciled.values()), 4),
            "remaining_usd": self.remaining,
        }

    def _save(self) -> None:
        if self.path is None:
            return
        data = {"limit_usd": self.limit_usd, "reserved": self.reserved, "submitted": self.submitted,
                "reconciled": self.reconciled}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    @classmethod
    def load(cls, path: Path, limit_usd: float) -> Budget:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return cls(
                limit_usd=float(data.get("limit_usd", limit_usd)),
                reserved=data.get("reserved", {}),
                submitted=data.get("submitted", {}),
                reconciled=data.get("reconciled", {}),
                path=path,
            )
        budget = cls(limit_usd=limit_usd, path=path)
        budget._save()
        return budget
