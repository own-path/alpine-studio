"""Alpine Studio host tools: knowledge, product contract, Ideogram 4.6 generation and precise
edits, measurement and evaluation, and campaign status.

These replace design-agent's multi-provider `generate_image`. Every image call goes through
`alpine.ideogram.IdeogramClient`, which enforces the production policy (native Ideogram 4.6,
4K tier, medium quality, async, quote then reserve). The key is read from settings on the host;
the sandbox only ever sees result files under /workspace/campaign/.

Campaign state (budget, job ledger, asset manifest, evaluations) lives on the host, one folder per
thread under `ALPINE_CAMPAIGN_ROOT`, so a retried tool call resumes the same job instead of paying
twice.
"""

from __future__ import annotations

import json
import posixpath
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, StructuredTool

from design_agent.alpine.assets import AssetStore
from design_agent.alpine.budget import Budget, BudgetExceeded
from design_agent.alpine.compiler import Direction, Reference, compile_spec
from design_agent.alpine.evaluation import Evaluation, Finding, best_candidate, criteria_for, measure_backdrop
from design_agent.alpine.ideogram import (
    EditRequest,
    GenerateRequest,
    IdeogramClient,
    IdeogramError,
    JobLedger,
    Upload,
)
from design_agent.alpine.knowledge import Knowledge
from design_agent.alpine.masks import boxes_from_fractions, build_mask, protected_drift
from design_agent.alpine.policy import GENERATE_PATH, POLICY, PolicyViolation, check_candidates, size_for
from design_agent.alpine.product import load_profile
from design_agent.config import Settings
from design_agent.tools.files import BackendFor, WorkspaceError, read_bytes, require_backend, write_bytes

SANDBOX_DIR = "/workspace/campaign"
SAFE_ID = re.compile(r"[A-Za-z0-9_.-]{1,80}")
ClientFactory = Callable[[Budget, JobLedger], IdeogramClient]


class Campaign:
    """One thread's campaign folder on the host."""

    def __init__(self, root: Path, limit_usd: float) -> None:
        root.mkdir(parents=True, exist_ok=True)
        self.root = root
        self.assets = AssetStore(root / "assets")
        self.ledger = JobLedger(root / "jobs.json")
        budget_path = root / "budget.json"
        self.budget = Budget.load(budget_path, limit_usd)
        self.evaluations_path = root / "evaluations.jsonl"

    def evaluations(self) -> dict[str, Evaluation]:
        found: dict[str, Evaluation] = {}
        if self.evaluations_path.exists():
            for line in self.evaluations_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    e = Evaluation.model_validate_json(line)
                    found[e.asset_id] = e
        return found

    def record(self, evaluation: Evaluation) -> None:
        with self.evaluations_path.open("a", encoding="utf-8") as handle:
            handle.write(evaluation.model_dump_json() + "\n")


def build_studio_tools(
    settings: Settings,
    project_root: Path,
    backend_for: BackendFor,
    thread_id_for: Callable[[Any], str],
    *,
    client_factory: ClientFactory | None = None,
) -> list[BaseTool]:
    brand_dir = (project_root / settings.alpine_brand_dir).resolve()
    campaigns = (project_root / settings.alpine_campaign_root).resolve()
    knowledge = Knowledge(brand_dir)
    key = settings.ideogram_api_key.get_secret_value() if settings.ideogram_api_key else ""

    def campaign_for(runtime: Any) -> Campaign:
        thread = re.sub(r"[^A-Za-z0-9_-]", "_", str(thread_id_for(runtime)))[:80] or "default"
        return Campaign(campaigns / thread, settings.alpine_campaign_budget_usd)

    def client_for(campaign: Campaign) -> IdeogramClient:
        if client_factory is not None:
            return client_factory(campaign.budget, campaign.ledger)
        return IdeogramClient(api_key=key, budget=campaign.budget, ledger=campaign.ledger)

    def product(product_id: str) -> Any:
        if not SAFE_ID.fullmatch(product_id):
            raise ValueError("unknown product id")
        return load_profile(brand_dir / "products" / f"{product_id}.json")

    async def upload_from(runtime: Any, campaign: Campaign, ref: str, role: str) -> tuple[Upload, dict[str, str]]:
        """A reference is a campaign asset id or a file under /workspace."""
        records = campaign.assets.records()
        if ref in records:
            data = campaign.assets.path_of(ref).read_bytes()
            return Upload(role, f"{ref}.png", data), {"role": role, "asset_id": ref}
        backend = require_backend(backend_for, runtime)
        data = await read_bytes(backend, ref, cap_mb=25)
        return Upload(role, posixpath.basename(ref), data), {"role": role, "path": ref}

    async def deliver(runtime: Any, campaign: Campaign, client: IdeogramClient, job: Any, **meta: Any) -> list[str]:
        backend = require_backend(backend_for, runtime)
        lines = []
        for item in job.results:
            data = await client.download(item.get("url", ""))
            record = campaign.assets.add(
                data,
                kind=meta.pop("kind", "candidate"),
                require_4k=True,
                endpoint=job.endpoint,
                ideogram_model=POLICY.model,
                quality=POLICY.quality,
                generation_id=job.generation_id,
                returned_prompt=item.get("prompt"),
                seed=item.get("seed"),
                cost_usd=(job.cost_usd or job.quote_usd or 0) / max(len(job.results), 1),
                **meta,
            )
            ext = posixpath.splitext(record.path)[1]
            path = await write_bytes(backend, f"{SANDBOX_DIR}/{record.asset_id}{ext}", data)
            state = "native 4K" if record.native_4k else "QUARANTINED: below 4K"
            lines.append(f"{record.asset_id}: {record.facts.width}x{record.facts.height} {state} -> {path}")
        return lines

    def retrieve_knowledge(query: str, topic: str | None = None) -> str:
        """Search the brand's Knowledge Factory and return entries with their status and sources.

        Topics: identity, photography-language, technical-apparel, creative-direction. Cite the
        entry ids you rely on; treat `observed` and `inferred` entries as guidance, not fact.
        """
        hits = knowledge.retrieve(query, topic)
        return json.dumps({"knowledge_version": knowledge.version, "entries": hits}, indent=1)

    def get_product_contract(product_id: str = "beta-jacket-mens") -> str:
        """The product's Fidelity Contract: critical, important and flexible attributes with the
        evidence for each, plus what is unknown. Read it before every generation and critique."""
        try:
            profile = product(product_id)
            contract = profile.contract()
        except (OSError, ValueError, KeyError) as error:
            return f"contract unavailable: {error}"
        return contract.model_dump_json(indent=1)

    async def quote_generation(
        runtime: ToolRuntime, prompt: str, num_images: int = 1, aspect: str = "4:5"
    ) -> str:
        """Price one text-only generation with Ideogram's dry run, without spending anything."""
        try:
            campaign = campaign_for(runtime)
            client = client_for(campaign)
            spec = GenerateRequest(prompt=prompt, num_images=num_images, size=size_for(aspect))
            fields, files = client.generate_form(spec)
            usd = await client.quote(GENERATE_PATH, fields, files)
            return f"quoted ${usd:.2f} for {num_images} image(s); ${campaign.budget.remaining:.2f} of the budget left."
        except (IdeogramError, PolicyViolation, ValueError) as error:
            return f"quote failed: {error}"

    async def generate_candidates(
        runtime: ToolRuntime,
        shot: str,
        concept_id: str,
        scene: str,
        identity_ref: str,
        product_refs: list[str],
        num_images: int,
        styling: str = "",
        light: str = "",
        camera: str = "",
        aspect: str | None = None,
        product_id: str = "beta-jacket-mens",
        seed: int | None = None,
    ) -> str:
        """Generate candidates with native Ideogram 4.6 at 4K, medium quality.

        shot is ecommerce, in_situ or editorial. You choose num_images (1 to 4) for how much this
        shot needs exploring; spend more on a new concept, fewer on a near-final one. identity_ref
        is the approved model's reference (a campaign asset id or /workspace path); product_refs are
        up to three product references. The compiler states the Fidelity Contract for you: write
        only the scene, styling, light and camera. Results land in /workspace/campaign/; look at
        every one, then call evaluate_candidate. Each call is quoted and reserved first.
        """
        try:
            check_candidates(num_images)
            campaign = campaign_for(runtime)
            contract = product(product_id).contract()
            refs = [Reference("model_identity", identity_ref)]
            roles = ("product_front", "product_rear", "product_detail")
            refs += [Reference(roles[min(i, 2)], p) for i, p in enumerate(product_refs[:3])]
            direction = Direction(
                shot=shot,  # type: ignore[arg-type]
                concept_id=concept_id,
                scene=scene,
                styling=styling,
                light=light,
                camera=camera,
                aspect=aspect,
            )
            spec = compile_spec(direction, contract, refs)
            uploads, provenance = [], []
            for ref in spec.references:
                upload, note = await upload_from(runtime, campaign, ref.path, ref.role)
                uploads.append(upload)
                provenance.append(note)
            client = client_for(campaign)
            job = await client.generate(
                GenerateRequest(
                    prompt=spec.prompt, num_images=num_images, images=tuple(uploads), size=spec.size, seed=seed
                )
            )
            lines = await deliver(
                runtime,
                campaign,
                client,
                job,
                campaign_id=campaign.root.name,
                product_id=spec.product_id,
                product_version=spec.product_version,
                knowledge_version=knowledge.version,
                creative_direction=f"{spec.shot}:{spec.concept_id}",
                prompt=spec.prompt,
                references=provenance,
                parameters={"size": spec.size, "num_images": num_images},
            )
            spent = f"${job.cost_usd or job.quote_usd or 0:.2f}"
            return "\n".join([f"generation {job.generation_id} ({spent}):", *lines,
                              f"budget left ${campaign.budget.remaining:.2f}"])
        except BudgetExceeded as error:
            return f"budget: {error}"
        except (IdeogramError, PolicyViolation, WorkspaceError, ValueError, KeyError, OSError) as error:
            return f"generation failed: {error}"

    async def precise_edit(
        runtime: ToolRuntime,
        asset_id: str,
        instruction: str,
        regions: list[list[float]] | None = None,
        reference_refs: list[str] | None = None,
    ) -> str:
        """Repair one named defect on a candidate with Ideogram 4.6 precise edit.

        Name only what changes and say what stays. regions are optional boxes as fractions
        [x0, y0, x1, y1] of the image to edit (everything else is masked as protected and its
        drift is measured afterwards); reference_refs are up to three images that guide the fix.
        The result is a new revision asset whose parent is asset_id; the original is kept.
        """
        try:
            campaign = campaign_for(runtime)
            source = campaign.assets.get(asset_id)
            base = campaign.assets.path_of(asset_id).read_bytes()
            mask = None
            if regions:
                size = (source.facts.width, source.facts.height)
                mask = Upload("mask", "mask.png", build_mask(size, boxes_from_fractions(size, regions)))
            refs = []
            for ref in (reference_refs or [])[:3]:
                upload, _ = await upload_from(runtime, campaign, ref, "reference")
                refs.append(upload)
            client = client_for(campaign)
            job = await client.precise_edit(
                EditRequest(prompt=instruction, image=Upload("image", f"{asset_id}.png", base),
                            references=tuple(refs), mask=mask)
            )
            lines = await deliver(
                runtime, campaign, client, job,
                kind="revision", parent=asset_id, campaign_id=campaign.root.name,
                product_id=source.product_id, product_version=source.product_version,
                knowledge_version=source.knowledge_version,
                creative_direction=source.creative_direction, prompt=instruction,
            )
            if mask is not None and job.results:
                newest = max(campaign.assets.records().values(), key=lambda r: r.created)
                drift = protected_drift(base, campaign.assets.path_of(newest.asset_id).read_bytes(), mask.data)
                lines.append(f"protected-region drift {drift:.2f} (threshold 4.0)")
            return "\n".join(lines) + f"\nbudget left ${campaign.budget.remaining:.2f}"
        except BudgetExceeded as error:
            return f"budget: {error}"
        except (IdeogramError, PolicyViolation, WorkspaceError, ValueError, KeyError, OSError) as error:
            return f"edit failed: {error}"

    def evaluation_criteria(shot: str, product_id: str = "beta-jacket-mens") -> str:
        """The checklist the independent critic must answer for this shot, one verdict each."""
        try:
            return json.dumps(criteria_for(product(product_id).contract(), shot), indent=1)
        except (OSError, ValueError) as error:
            return f"criteria unavailable: {error}"

    def evaluate_candidate(
        runtime: ToolRuntime, asset_id: str, evaluator: str, findings: list[dict[str, Any]], shot: str
    ) -> str:
        """Record the critic's verdicts for one asset and get the code-owned decision.

        findings: one per criterion from evaluation_criteria, each {criterion, verdict
        (PASS|FAIL|UNCERTAIN|NOT_APPLICABLE), observation, critical, fix}. evaluator names who
        judged it (the critic helper's model, or "manual review"). Pixel measurements are added
        here and override the critic. Returns approve, revise (with the fixes) or reject.
        """
        try:
            campaign = campaign_for(runtime)
            record = campaign.assets.get(asset_id)
            parsed = [Finding.model_validate(f) for f in findings]
            if shot == "ecommerce":
                parsed = [f for f in parsed if f.criterion != "backdrop"]
                parsed.append(measure_backdrop(campaign.assets.path_of(asset_id).read_bytes()))
            evaluation = Evaluation(asset_id=asset_id, evaluator=evaluator, findings=parsed)
            campaign.record(evaluation)
            decision = evaluation.decision(native_4k=record.native_4k)
            if decision == "approve":
                campaign.assets.update(asset_id, approval="approved")
            elif decision == "reject":
                campaign.assets.update(asset_id, approval="rejected")
            fixes = [f"- {f.criterion}: {f.fix}" for f in evaluation.blocking if f.fix]
            return "\n".join([f"{asset_id}: {decision} (score {evaluation.score})", *fixes])
        except (KeyError, ValueError, OSError) as error:
            return f"evaluation failed: {error}"

    def get_campaign_status(runtime: ToolRuntime) -> str:
        """Budget, every asset with its lineage and approval, and the best candidate so far."""
        campaign = campaign_for(runtime)
        records = campaign.assets.records()
        evaluations = campaign.evaluations()
        best = best_candidate(list(evaluations.values()), {k: r.native_4k for k, r in records.items()})
        return json.dumps(
            {
                "budget": campaign.budget.summary(),
                "assets": [
                    {"asset_id": r.asset_id, "kind": r.kind, "parent": r.parent, "approval": r.approval,
                     "size": f"{r.facts.width}x{r.facts.height}", "native_4k": r.native_4k,
                     "direction": r.creative_direction}
                    for r in records.values()
                ],
                "best_candidate": best.asset_id if best else None,
            },
            indent=1,
        )

    functions: list[Callable[..., Any]] = [
        retrieve_knowledge,
        get_product_contract,
        evaluation_criteria,
        evaluate_candidate,
        get_campaign_status,
    ]
    coroutines: list[Callable[..., Any]] = [quote_generation, generate_candidates, precise_edit]
    return [StructuredTool.from_function(func=f, name=f.__name__) for f in functions] + [
        StructuredTool.from_function(coroutine=f, name=f.__name__) for f in coroutines
    ]
