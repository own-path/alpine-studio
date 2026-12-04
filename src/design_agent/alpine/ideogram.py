"""The single native Ideogram 4.6 client.

Every generative call in Alpine Studio goes through `IdeogramClient`. It:

- POSTs only to the two native 4.6 endpoints (`policy.ALLOWED_POST_PATHS`); auto routing, other
  models and other providers are refused before any network I/O;
- writes the fixed production fields itself (4K tier, medium quality, async) and rejects any
  caller attempt to set them;
- quotes each request with `dry_run`, reserves the quote in the campaign budget, then submits;
- records the request fingerprint and provider `generation_id` before polling, so a retry of the
  same request polls the existing job instead of paying for a second one;
- polls with backoff and honours `Retry-After`; downloads results at once and validates the real
  pixels (temporary provider URLs are never kept as references).

The key comes from `IDEOGRAM_API_KEY` on the host. It never reaches prompts, the sandbox or logs.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import threading
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx

from design_agent.alpine.assets import inspect_bytes
from design_agent.alpine.budget import Budget
from design_agent.alpine.policy import (
    ALLOWED_MEDIA,
    ALLOWED_POST_PATHS,
    BASE_URL,
    GENERATE_PATH,
    MAX_EDIT_REFERENCES,
    MAX_EDIT_REFERENCES_WITH_MASK,
    MAX_EDIT_UPLOAD_BYTES,
    MAX_GENERATE_UPLOAD_BYTES,
    MAX_SOURCE_IMAGES,
    MAX_SOURCES_WITH_MASK,
    POLICY,
    POLL_PATH,
    PRECISE_EDIT_PATH,
    PolicyViolation,
    check_four_k,
    is_four_k,
)

#: Fields only the policy may write. A caller passing any of them is a policy violation.
FIXED_FIELDS = frozenset(
    {"model", "quality", "size", "resolution", "resolution_tier", "aspect_ratio", "async",
     "rendering_speed", "num_images"}
)
#: Hosts results may be downloaded from (Ideogram's own CDN), so a crafted URL cannot make the
#: host fetch an internal address.
RESULT_HOSTS = frozenset({"ideogram.ai", "api.ideogram.ai"})


class IdeogramError(RuntimeError):
    """Why a request did not produce images, safe to show the agent. Never contains the key."""


@dataclass(frozen=True)
class Upload:
    """One file in a multipart request, with the role the compiler assigned it."""

    role: str
    filename: str
    data: bytes

    @property
    def media_type(self) -> str:
        return inspect_bytes(self.data).media_type


@dataclass(frozen=True)
class GenerateRequest:
    prompt: str
    num_images: int
    images: tuple[Upload, ...] = ()  # images[0] is the base being edited when present
    mask: Upload | None = None
    size: str | None = None  # from policy.size_for(); omitted automatically with a mask
    magic_prompt: str | None = None
    seed: int | None = None
    extra: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class EditRequest:
    prompt: str
    image: Upload
    num_images: int = 1
    references: tuple[Upload, ...] = ()
    mask: Upload | None = None
    context_window: str | None = None
    seed: int | None = None


@dataclass(frozen=True)
class Result:
    url: str
    resolution: str
    seed: int | None
    prompt: str | None
    is_image_safe: bool


@dataclass
class Job:
    fingerprint: str
    endpoint: str
    status: Literal["quoted", "submitted", "completed", "failed", "unknown"]
    generation_id: str | None = None
    quote_usd: float | None = None
    cost_usd: float | None = None
    results: list[dict[str, Any]] = field(default_factory=list)
    failure: str | None = None


class JobLedger:
    """Request fingerprint -> job, persisted. Claiming a fingerprint is atomic, so two coroutines
    submitting the same request produce one provider job."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        if path is not None and path.exists():
            for key, value in json.loads(path.read_text(encoding="utf-8")).items():
                self._jobs[key] = Job(**value)

    def get(self, fingerprint: str) -> Job | None:
        return self._jobs.get(fingerprint)

    def claim(self, job: Job) -> bool:
        with self._lock:
            existing = self._jobs.get(job.fingerprint)
            if existing is not None and existing.status != "failed":
                return False
            self._jobs[job.fingerprint] = job
            self._save()
            return True

    def save(self, job: Job) -> None:
        with self._lock:
            self._jobs[job.fingerprint] = job
            self._save()

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: vars(v) for k, v in self._jobs.items()}, indent=2), "utf-8")
        tmp.replace(self.path)


def fingerprint(endpoint: str, fields: Mapping[str, str], files: Sequence[tuple[str, Upload]]) -> str:
    digest = hashlib.sha256(endpoint.encode())
    for key in sorted(fields):
        digest.update(f"\0{key}={fields[key]}".encode())
    for name, upload in files:
        digest.update(f"\0{name}:".encode() + hashlib.sha256(upload.data).digest())
    return digest.hexdigest()[:32]


def _check_upload(upload: Upload, cap: int) -> None:
    if len(upload.data) > cap:
        raise PolicyViolation(f"{upload.filename} is larger than {cap // (1024 * 1024)} MB.")
    if upload.media_type not in ALLOWED_MEDIA:
        raise PolicyViolation(f"{upload.filename}: only JPEG, PNG or WEBP.")


def validate_generate(request: GenerateRequest) -> None:
    if not request.prompt.strip():
        raise PolicyViolation("the prompt is empty.")
    if FIXED_FIELDS & set(request.extra):
        raise PolicyViolation(
            f"{sorted(FIXED_FIELDS & set(request.extra))} are fixed by the production policy."
        )
    cap = MAX_SOURCES_WITH_MASK if request.mask else MAX_SOURCE_IMAGES
    if len(request.images) > cap:
        raise PolicyViolation(f"at most {cap} source images{' with a mask' if request.mask else ''}.")
    for upload in request.images:
        _check_upload(upload, MAX_GENERATE_UPLOAD_BYTES)
    if request.mask is not None:
        if not request.images:
            raise PolicyViolation("a mask needs a base image as the first source image.")
        _check_upload(request.mask, MAX_GENERATE_UPLOAD_BYTES)
        _check_mask(request.mask, request.images[0], require_4k_base=True)
        if request.size is not None:
            raise PolicyViolation("a masked request inherits the base image's size; omit size.")
    elif request.size and request.size != POLICY.default_size:
        w, h = (int(v) for v in request.size.split("x"))
        check_four_k(w, h)


def validate_edit(request: EditRequest) -> None:
    if not request.prompt.strip():
        raise PolicyViolation("the edit instruction is empty.")
    _check_upload(request.image, MAX_EDIT_UPLOAD_BYTES)
    facts = inspect_bytes(request.image.data)
    if not is_four_k(facts.width, facts.height):
        raise PolicyViolation(
            f"the source is {facts.width}x{facts.height}; precise edits run only on native 4K "
            "production assets."
        )
    cap = MAX_EDIT_REFERENCES_WITH_MASK if request.mask else MAX_EDIT_REFERENCES
    if len(request.references) > cap:
        raise PolicyViolation(f"at most {cap} reference images{' with a mask' if request.mask else ''}.")
    for upload in request.references:
        _check_upload(upload, MAX_EDIT_UPLOAD_BYTES)
    if request.mask is not None:
        _check_upload(request.mask, MAX_EDIT_UPLOAD_BYTES)
        _check_mask(request.mask, request.image, require_4k_base=False)


def _check_mask(mask: Upload, base: Upload, *, require_4k_base: bool) -> None:
    from design_agent.alpine.masks import mask_report

    m, b = inspect_bytes(mask.data), inspect_bytes(base.data)
    if (m.width, m.height) != (b.width, b.height):
        raise PolicyViolation(
            f"mask is {m.width}x{m.height} but the base is {b.width}x{b.height}; they must match."
        )
    if require_4k_base and not is_four_k(b.width, b.height):
        raise PolicyViolation("a masked generation's output inherits the base size, which is below 4K.")
    report = mask_report(mask.data)
    if report["black_fraction"] == 0 or report["white_fraction"] == 0:
        raise PolicyViolation("a mask must contain both black (edit) and white (keep) areas.")


Sleep = Callable[[float], Awaitable[None]]


class IdeogramClient:
    """Async client bound to one campaign's budget and job ledger."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        budget: Budget,
        ledger: JobLedger | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        concurrency: int = 2,
        poll_interval: float = 3.0,
        poll_timeout: float = 600.0,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get("IDEOGRAM_API_KEY", "")
        if not key:
            raise IdeogramError("IDEOGRAM_API_KEY is not set on the host.")
        self._key = key
        self.budget = budget
        self.ledger = ledger or JobLedger(None)
        self._transport = transport
        self._slots = asyncio.Semaphore(concurrency)
        self.poll_interval = poll_interval
        self.poll_timeout = poll_timeout
        self._sleep = sleep

    def __repr__(self) -> str:  # never show the key
        return f"IdeogramClient(budget_remaining={self.budget.remaining})"

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=BASE_URL,
            headers={"Api-Key": self._key},
            transport=self._transport,
            timeout=httpx.Timeout(120.0, connect=15.0),
            follow_redirects=False,
        )

    # -- request building ---------------------------------------------------------------------

    @staticmethod
    def generate_form(request: GenerateRequest) -> tuple[dict[str, str], list[tuple[str, Upload]]]:
        validate_generate(request)
        fields = {
            "prompt": request.prompt,
            **POLICY.generate_fields(
                num_images=request.num_images,
                size=request.size,
                masked=request.mask is not None,
                magic_prompt=request.magic_prompt,
            ),
            **dict(request.extra),
        }
        if request.seed is not None:
            fields["seed"] = str(request.seed)
        files = [("images", upload) for upload in request.images]
        if request.mask is not None:
            files.append(("mask", request.mask))
        return fields, files

    @staticmethod
    def edit_form(request: EditRequest) -> tuple[dict[str, str], list[tuple[str, Upload]]]:
        validate_edit(request)
        fields = {"prompt": request.prompt, **POLICY.edit_fields(num_images=request.num_images)}
        if request.context_window:
            fields["context_window"] = request.context_window
        if request.seed is not None:
            fields["seed"] = str(request.seed)
        files: list[tuple[str, Upload]] = [("image", request.image)]
        files += [("reference_images", upload) for upload in request.references]
        if request.mask is not None:
            files.append(("mask", request.mask))
        return fields, files

    # -- execution ----------------------------------------------------------------------------

    async def quote(self, endpoint: str, fields: Mapping[str, str], files: Sequence[tuple[str, Upload]]) -> float:
        response = await self._post(endpoint, fields, files, dry_run=True)
        payload = response.json()
        for key in ("total_cost_usd", "price_usd", "cost_usd", "amount_usd"):
            if key in payload:
                return float(payload[key])
        for key in ("usd_micros", "total_cost_usd_micros", "price_usd_micros", "cost_usd_micros"):
            if key in payload:
                return float(payload[key]) / 1_000_000
        raise IdeogramError(f"unrecognised price quote: {sorted(payload)}")

    async def generate(self, request: GenerateRequest) -> Job:
        fields, files = self.generate_form(request)
        return await self._run(GENERATE_PATH, fields, files)

    async def precise_edit(self, request: EditRequest) -> Job:
        fields, files = self.edit_form(request)
        return await self._run(PRECISE_EDIT_PATH, fields, files)

    async def _run(self, endpoint: str, fields: dict[str, str], files: list[tuple[str, Upload]]) -> Job:
        key = fingerprint(endpoint, fields, files)
        existing = self.ledger.get(key)
        if existing is not None and existing.status == "completed":
            return existing
        if existing is not None and existing.generation_id and existing.status in {"submitted", "unknown"}:
            return await self._poll(existing)
        if existing is not None and existing.status == "unknown" and not existing.generation_id:
            raise IdeogramError(
                "an earlier identical submission ended in an ambiguous network failure and may have "
                "run; not resubmitting automatically. Check the Ideogram dashboard, then retry with a "
                "different seed if it did not run."
            )
        quote = await self.quote(endpoint, fields, files)
        job = Job(fingerprint=key, endpoint=endpoint, status="quoted", quote_usd=quote)
        if not self.ledger.claim(job):
            again = self.ledger.get(key)
            assert again is not None
            return await self._poll(again) if again.generation_id else again
        self.budget.reserve(key, quote)
        async with self._slots:
            try:
                response = await self._post(endpoint, fields, files)
            except (httpx.TimeoutException, httpx.NetworkError):
                job.status = "unknown"  # it may have been accepted: never blind-retry
                self.ledger.save(job)
                self.budget.submit(key)
                raise IdeogramError("the request's outcome is unknown (network failure after sending).") from None
            except IdeogramError:
                job.status = "failed"
                self.ledger.save(job)
                self.budget.release(key)
                raise
        payload = response.json()
        job.generation_id = payload.get("generation_id")
        job.status = "submitted"
        self.ledger.save(job)
        self.budget.submit(key)
        if payload.get("data"):  # a synchronous answer (async was refused upstream)
            job.results = list(payload["data"])
            job.status = "completed"
            self.ledger.save(job)
            return job
        if not job.generation_id:
            job.status = "unknown"
            self.ledger.save(job)
            raise IdeogramError("Ideogram accepted the request but returned no generation_id.")
        return await self._poll(job)

    async def _poll(self, job: Job) -> Job:
        assert job.generation_id
        waited = 0.0
        delay = self.poll_interval
        async with self._client() as client:
            while waited <= self.poll_timeout:
                response = await client.get(POLL_PATH.format(generation_id=job.generation_id))
                if response.status_code == 429:
                    pause = float(response.headers.get("Retry-After", delay))
                    await self._sleep(pause)
                    waited += pause
                    continue
                if response.status_code != 200:
                    raise IdeogramError(f"polling failed: HTTP {response.status_code}.")
                payload = response.json()
                status = payload.get("status")
                if status == "completed":
                    job.status = "completed"
                    job.results = list(payload.get("data") or [])
                    micros = payload.get("usage_cost_usd_micros", payload.get("usd_micros"))
                    if micros is not None:
                        job.cost_usd = micros / 1_000_000
                        self.budget.reconcile(job.fingerprint, job.cost_usd)
                    self.ledger.save(job)
                    return job
                if status == "failed":
                    job.status = "failed"
                    job.failure = payload.get("failure_reason") or "failed"
                    self.ledger.save(job)
                    raise IdeogramError(f"generation failed: {job.failure}.")
                await self._sleep(delay)
                waited += delay
                delay = min(delay * 1.5, 20.0)
        self.ledger.save(job)  # still submitted: a later call resumes polling, never resubmits
        raise IdeogramError(
            f"generation {job.generation_id} is still running after {int(self.poll_timeout)}s; "
            "it will be picked up on the next call."
        )

    async def _post(
        self,
        endpoint: str,
        fields: Mapping[str, str],
        files: Sequence[tuple[str, Upload]],
        *,
        dry_run: bool = False,
    ) -> httpx.Response:
        # The HTTP boundary: the last place a non-policy request could escape, so check again.
        if endpoint not in ALLOWED_POST_PATHS:
            raise PolicyViolation(f"{endpoint} is not a native Ideogram 4.6 endpoint.")
        if fields.get("quality") != POLICY.quality:
            raise PolicyViolation("quality is fixed at medium.")
        if endpoint == GENERATE_PATH and "mask" not in {n for n, _ in files}:
            size = fields.get("size", "")
            if size != POLICY.default_size:
                check_four_k(*(int(v) for v in size.split("x")))
        multipart = [(name, (u.filename, u.data, u.media_type)) for name, u in files]
        async with self._client() as client:
            for attempt in range(3):
                response = await client.post(
                    endpoint,
                    params={"dry_run": "true"} if dry_run else None,
                    data=dict(fields),
                    files=multipart or None,
                )
                if response.status_code == 429:
                    payload = _safe_json(response)
                    if payload.get("reject_reason") not in (None, "inflight_limit"):
                        raise IdeogramError(f"Ideogram refused: {payload.get('reject_reason')}.")
                    await self._sleep(float(response.headers.get("Retry-After", 5 * (attempt + 1))))
                    continue
                break
        if response.status_code == 200:
            return response
        payload = _safe_json(response)
        reason = payload.get("reject_reason") or payload.get("error") or ""
        messages = {
            400: "Ideogram rejected the request as invalid",
            401: "the Ideogram key was refused",
            402: "the Ideogram account has no credits or hit a plan limit (never auto-purchased)",
            422: "the prompt did not pass Ideogram's safety checks",
            429: "Ideogram is rate limiting this account",
            503: "Ideogram is temporarily unavailable",
        }
        message = messages.get(response.status_code, f"Ideogram returned HTTP {response.status_code}")
        raise IdeogramError(f"{message}{': ' + str(reason)[:200] if reason else ''}.")

    async def download(self, url: str) -> bytes:
        host = httpx.URL(url).host
        if httpx.URL(url).scheme != "https" or not any(
            host == allowed or host.endswith("." + allowed) for allowed in RESULT_HOSTS
        ):
            raise IdeogramError(f"refusing to download a result from {host or 'an unknown host'}.")
        async with httpx.AsyncClient(transport=self._transport, timeout=120, follow_redirects=False) as client:
            response = await client.get(url)
        if response.status_code != 200:
            raise IdeogramError(f"result download failed: HTTP {response.status_code}.")
        return response.content


def results_of(job: Job) -> list[Result]:
    return [
        Result(
            url=item.get("url") or "",
            resolution=item.get("resolution", ""),
            seed=item.get("seed"),
            prompt=item.get("prompt"),
            is_image_safe=bool(item.get("is_image_safe", True)),
        )
        for item in job.results
    ]


def _safe_json(response: httpx.Response) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError:
        return {}
    return payload if isinstance(payload, dict) else {}
