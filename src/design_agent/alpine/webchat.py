# ruff: noqa: BLE001, B008
"""Alpine Studio chat: a local, centered chat UI over the real production pipeline.

Start from one image, iterate from there:

1. Upload a product image and write a brief. The studio refuses briefs that ask for a face.
2. It compiles a face-free prompt and calls native Ideogram 4.6 (4K, medium, async), quoting
   first and reserving the quote in the campaign budget.
3. Every candidate is checked: real pixel size, local face scan (OpenCV), backdrop colour for
   ecommerce, and, when OPENROUTER_API_KEY is set, the independent Nemotron critic across the
   eight quality gates. The studio recommends the best candidate and the next step on its own.
4. You choose, give feedback, or press the suggested fix. Local feedback becomes a precise edit
   with a preservation contract; scene-level feedback becomes a new generation from the chosen
   image. Every result is checked again.
5. Approval is always yours. Approved files are copied to the campaign's exports folder.

Run: `uv run alpine-studio` (or `python -m design_agent.alpine.webchat`) and open
http://127.0.0.1:8765. Keys come from the environment or `.env`; they never reach the page.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from PIL import Image

from design_agent.alpine.assets import AssetStore
from design_agent.alpine.budget import Budget, BudgetExceeded
from design_agent.alpine.compiler import (
    EXCLUSIONS,
    FACE_FREE,
    FACE_FREE_TAIL,
    FaceRequested,
    check_face_free_brief,
)
from design_agent.alpine.context import (
    SECTIONS,
    Characteristic,
    PhotographicContext,
    measure_context,
)
from design_agent.alpine.edits import Defect, EditIntent, compile_edit_prompt
from design_agent.alpine.evaluation import (
    Evaluation,
    Finding,
    best_candidate,
    measure_backdrop,
    measure_technical,
)
from design_agent.alpine.faces import face_gate, scan_faces
from design_agent.alpine.ideogram import (
    EditRequest,
    GenerateRequest,
    IdeogramClient,
    IdeogramError,
    JobLedger,
    Upload,
    results_of,
)
from design_agent.alpine.policy import PolicyViolation, size_for

ROOT = Path(os.environ.get("ALPINE_CAMPAIGN_ROOT", "workspace/campaigns"))
CAMPAIGN = ROOT / "chat"
BUDGET_USD = float(os.environ.get("ALPINE_CAMPAIGN_BUDGET_USD", "25") or 25)
SHOTS = {
    "ecommerce": (
        "4:5",
        "neck_down",
        "Ecommerce studio photograph on a seamless light warm grey backdrop "
        "(#E9E4DF), soft even key light from front left, gentle contact shadow, full garment visible.",
    ),
    "in_situ": (
        "3:2",
        "rear_facing",
        "In-situ alpine photograph: real mountain terrain, natural weather "
        "and wind, the garment in use, ground contact and atmosphere consistent.",
    ),
    "editorial": (
        "4:5",
        "head_turned_away",
        "Editorial alpine photograph with a strong composition, "
        "natural light, restrained colour grading, documentary realism.",
    ),
}
#: Feedback about the whole scene regenerates; anything else is a precise local edit.
SCENE_WORDS = (
    "background",
    "scene",
    "location",
    "pose",
    "angle",
    "composition",
    "crop",
    "framing",
    "lighting",
    "light",
    "weather",
    "different",
    "new",
    "another",
    "redo",
    "regenerate",
    "mountain",
    "snow",
    "rain",
    "studio",
    "outdoor",
    "wider",
    "closer",
)
CRITIC_MODEL = os.environ.get(
    "DESIGN_AGENT_LOOK_MODEL", "openai:nvidia/nemotron-3.5-super-vl"
).split(":", 1)[-1]

app = FastAPI(title="Alpine Studio")
STATE: dict[str, Any] = {"sessions": {}}


def _load_env() -> None:
    """Read `.env` into the process environment without overriding what is already set."""
    path = Path(".env")
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"\s*([A-Z0-9_]+)\s*=\s*(.*)", line)
        if not match or match.group(1) in os.environ:
            continue
        value = match.group(2).split(" #")[0].strip().strip('"').strip("'")
        if value:
            os.environ[match.group(1)] = value


def _store() -> AssetStore:
    return AssetStore(CAMPAIGN)


def _client() -> IdeogramClient:
    budget = Budget.load(CAMPAIGN / "budget.json", BUDGET_USD)
    return IdeogramClient(budget=budget, ledger=JobLedger(CAMPAIGN / "jobs.json"))


def _thumb(data: bytes, side: int = 1024) -> bytes:
    with Image.open(io.BytesIO(data)) as image:
        rgb = image.convert("RGB")
        rgb.thumbnail((side, side))
        out = io.BytesIO()
        rgb.save(out, "JPEG", quality=88)
        return out.getvalue()


def nearest_aspect(width: int, height: int) -> str:
    from design_agent.alpine.policy import FOUR_K_SIZES

    return min(
        FOUR_K_SIZES,
        key=lambda a: abs(int(a.split(":")[0]) / int(a.split(":")[1]) - width / height),
    )


def build_prompt(
    brief: str, shot: str, feedback: str = "", context: PhotographicContext | None = None
) -> str:
    _, strategy, look = SHOTS[shot]
    garment = "; ".join(context.clauses("garment")[:6]) if context else ""
    parts = [
        look,
        "Image 1 is the product reference: dress the synthetic model in exactly this jacket and preserve "
        "it exactly: colour, panel layout, seams, zips and zip garages, pocket count and placement, hood "
        "shape, hem and cuffs, and the logo's size and position. Do not invent details.",
        f"Product as analysed from the reference: {garment}." if garment else "",
        brief.strip(),
        feedback.strip(),
        FACE_FREE[strategy],
        FACE_FREE_TAIL,
        EXCLUSIONS,
    ]
    return " ".join(p for p in parts if p)


async def analyse(asset_id: str, data: bytes) -> PhotographicContext:
    """Photographic Context Lock: pixel measurements plus the vision model's labelled analysis of
    lighting, camera, model posture, garment, environment, optics and composition."""
    measured = measure_context(asset_id, data)
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        return measured
    instruction = (
        "Analyse this photograph so a later edit stays consistent with it. Return JSON only, with keys "
        f"{list(SECTIONS)}; each maps short characteristic names to "
        '{"value":"...","status":"observed|inferred|uncertain"}. Cover: lighting (key direction, '
        "softness, colour temperature, fill, shadows), camera (viewpoint, height, angle, apparent focal "
        "length), model (posture, stance, arm and hand position, build, which way the body faces; never "
        "describe or identify a face), garment (colour, material, fit, folds, visible details), "
        "environment (setting, backdrop, weather), optics (depth of field, sharpness, grain) and "
        "composition (framing, crop edges, subject placement). Say inferred for estimates such as focal "
        "length, never as fact."
    )
    uri = "data:image/jpeg;base64," + base64.b64encode(_thumb(data)).decode()
    try:
        async with httpx.AsyncClient(timeout=180) as http:
            response = await http.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": CRITIC_MODEL,
                    "temperature": 0.1,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": instruction},
                                {"type": "image_url", "image_url": {"url": uri}},
                            ],
                        }
                    ],
                },
            )
        response.raise_for_status()
        text = response.json()["choices"][0]["message"]["content"] or ""
        raw = json.loads(text[text.find("{") : text.rfind("}") + 1])
        sections: dict[str, dict[str, Characteristic]] = {}
        for section in SECTIONS:
            items = raw.get(section) or {}
            sections[section] = {
                str(k): Characteristic(
                    value=str(v.get("value", v)) if isinstance(v, dict) else str(v),
                    status=v.get("status", "observed")
                    if isinstance(v, dict)
                    and v.get("status") in ("observed", "inferred", "uncertain")
                    else "observed",
                )
                for k, v in items.items()
            }
        return PhotographicContext(asset_id=asset_id, **sections).merged(measured)
    except Exception:  # analysis is evidence; fall back to measurements
        return measured


def context_view(context: PhotographicContext) -> dict[str, list[list[str]]]:
    return {
        s: [[k.replace("_", " "), c.value, c.status] for k, c in getattr(context, s).items()]
        for s in SECTIONS
        if getattr(context, s)
    }


async def context_for(session: dict[str, Any], asset_id: str, data: bytes) -> PhotographicContext:
    cached = session["contexts"].get(asset_id)
    if cached is None:
        cached = session["contexts"][asset_id] = await analyse(asset_id, data)
    return cached


async def critic(data: bytes, reference: bytes | None, shot: str) -> tuple[list[Finding], str]:
    """The independent critic (Nemotron through OpenRouter). Returns no findings without a key."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        return [], "critic off: set OPENROUTER_API_KEY for the Nemotron critic"
    gates = (
        "face_free, product_fidelity, human_realism, physical_realism, photographic_realism, "
        "brand_alignment" + (", environmental_realism" if shot != "ecommerce" else "")
    )
    instruction = (
        "You are an independent photo critic for AI-generated technical apparel photography. The first "
        "image is the candidate; the second, if present, is the product reference. Judge each gate: "
        f"{gates}. face_free FAILS if any human facial feature is visible anywhere (eyes, nose, lips, "
        "chin, a profile), including partial features at the frame edge and reflections; a blurred or "
        "featureless face also FAILS. Compare the jacket to the reference detail by detail. Reply with "
        'JSON only: {"findings":[{"gate":"...","verdict":"PASS|FAIL|UNCERTAIN","severity":'
        '"critical|major|minor","observation":"...","region":"...","fix":"one sentence edit '
        'instruction or empty"}],"summary":"one sentence"}'
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": instruction}]
    for image in (data, reference):
        if image:
            uri = "data:image/jpeg;base64," + base64.b64encode(_thumb(image)).decode()
            content.append({"type": "image_url", "image_url": {"url": uri}})
    try:
        async with httpx.AsyncClient(timeout=180) as http:
            response = await http.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": CRITIC_MODEL,
                    "messages": [{"role": "user", "content": content}],
                    "temperature": 0.1,
                },
            )
        response.raise_for_status()
        text = response.json()["choices"][0]["message"]["content"] or ""
        payload = json.loads(text[text.find("{") : text.rfind("}") + 1])
    except Exception as error:  # the critic is evidence, never a hard dependency
        return [], f"critic unavailable ({type(error).__name__}); gates it covers stay UNCERTAIN"
    findings = []
    for i, item in enumerate(payload.get("findings", [])):
        try:
            findings.append(
                Finding(
                    id=f"critic-{i}",
                    gate=item["gate"],
                    verdict=item.get("verdict", "UNCERTAIN"),
                    severity=item.get("severity", "major"),
                    observation=item.get("observation", ""),
                    region=item.get("region", ""),
                    evidence=item.get("fix", ""),
                    source="critic",
                )
            )
        except Exception:  # noqa: S112 - skip malformed findings, keep the rest
            continue
    return findings, str(payload.get("summary", ""))


async def evaluate(
    asset_id: str, data: bytes, shot: str, reference: bytes | None
) -> dict[str, Any]:
    record = _store().get(asset_id)
    aspect = SHOTS[shot][0]
    findings = [
        measure_technical(
            record.facts.width,
            record.facts.height,
            native_4k=record.native_4k,
            media_type=record.facts.media_type,
            aspect=aspect,
        )
    ]
    if shot == "ecommerce":
        findings.append(measure_backdrop(data))
    critic_findings, summary = await critic(data, reference, shot)
    face_critic = next((f for f in critic_findings if f.gate == "face_free"), None)
    findings.append(face_gate(face_critic, scan_faces(data)))
    findings += [f for f in critic_findings if f.gate != "face_free"]
    evaluation = Evaluation(
        asset_id=asset_id,
        shot=shot,
        evaluator=CRITIC_MODEL if critic_findings else "code measurements only",
        findings=findings,
    )
    fixes = [
        f for f in evaluation.blocking if f.verdict == "FAIL" and f.gate != "technical_compliance"
    ]
    return {
        "evaluation": evaluation,
        "gates": evaluation.gates,
        "decision": evaluation.decision(),
        "summary": summary,
        "issues": [
            {
                "gate": f.gate,
                "verdict": f.verdict,
                "severity": f.severity,
                "text": f.observation,
                "fix": f.evidence,
            }
            for f in findings
            if f.verdict != "PASS"
        ],
        "fix": (fixes[0].evidence or fixes[0].observation) if fixes else "",
    }


async def _deliver(
    job: Any,
    client: IdeogramClient,
    *,
    parent: str | None,
    prompt: str,
    endpoint: str,
    session: dict[str, Any],
) -> list[dict[str, Any]]:
    store = _store()
    cards = []
    reference = session.get("reference")
    for result in results_of(job):
        if not result.url:
            continue
        data = await client.download(result.url)
        record = store.add(
            data,
            kind="candidate" if endpoint == "generate" else "revision",
            require_4k=True,
            parent=parent,
            prompt=prompt,
            endpoint=endpoint,
            ideogram_model="ideogram-4-6",
            quality="medium",
            generation_id=job.generation_id,
            seed=result.seed,
            cost_usd=job.cost_usd,
        )
        verdict = await evaluate(record.asset_id, data, session["shot"], reference)
        session["evaluations"][record.asset_id] = verdict["evaluation"]
        cards.append(
            {
                "id": record.asset_id,
                "url": f"/asset/{record.asset_id}",
                "size": f"{record.facts.width}x{record.facts.height}",
                **{k: v for k, v in verdict.items() if k != "evaluation"},
            }
        )
    return cards


def _reply(
    session: dict[str, Any], cards: list[dict[str, Any]], verb: str, client: IdeogramClient
) -> dict[str, Any]:
    best = best_candidate([session["evaluations"][c["id"]] for c in cards])
    pick = best.asset_id if best else None
    chosen = next((c for c in cards if c["id"] == pick), None)
    if chosen is None:
        text = f"{verb}, but nothing came back to review."
    elif chosen["decision"] == "ready_for_human_approval":
        text = f"{verb}. I recommend {pick}: every mandatory gate passes. Approve it, or tell me what to change."
    elif chosen["fix"]:
        text = f"{verb}. Best so far is {pick}, but it has a blocking issue. I can fix it with a precise edit: {chosen['fix']}"
    else:
        text = (
            f"{verb}. Best so far is {pick} ({chosen['decision'].replace('_', ' ')}). Some gates are "
            "uncertain and need your eye before approval."
        )
    return {
        "text": text,
        "cards": cards,
        "recommended": pick,
        "budget": {"remaining": client.budget.remaining, "limit": client.budget.limit_usd},
    }


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return PAGE


@app.get("/asset/{asset_id}")
def asset(asset_id: str) -> FileResponse:
    try:
        return FileResponse(_store().path_of(asset_id))
    except KeyError:
        raise HTTPException(404) from None


@app.get("/api/status")
def status() -> dict[str, Any]:
    _load_env()
    budget = Budget.load(CAMPAIGN / "budget.json", BUDGET_USD)
    return {
        "ideogram": bool(os.environ.get("IDEOGRAM_API_KEY")),
        "critic": bool(os.environ.get("OPENROUTER_API_KEY")),
        "critic_model": CRITIC_MODEL,
        "budget": {"remaining": budget.remaining, "limit": budget.limit_usd},
    }


@app.post("/api/start")
async def start(
    image: UploadFile = File(...),
    brief: str = Form(""),
    shot: str = Form("ecommerce"),
    count: int = Form(2),
    action: str = Form("generate"),
) -> JSONResponse:
    _load_env()
    if shot not in SHOTS:
        raise HTTPException(400, f"shot must be one of {sorted(SHOTS)}")
    data = await image.read()
    try:
        check_face_free_brief(brief)
        reference = _store().add(data, kind="product_reference", notes=["uploaded product reference"])
        upload_context = await analyse(reference.asset_id, data)
        if action == "analyse":
            session_id = uuid.uuid4().hex[:8]
            STATE["sessions"][session_id] = {
                "shot": shot,
                "brief": brief,
                "reference": data,
                "reference_id": reference.asset_id,
                "evaluations": {},
                "contexts": {reference.asset_id: upload_context},
            }
            card = {
                "id": reference.asset_id,
                "url": f"/asset/{reference.asset_id}",
                "size": f"{reference.facts.width}x{reference.facts.height}",
                "gates": {},
                "decision": "your call",
                "summary": "your uploaded image",
                "issues": [],
                "fix": "",
            }
            return JSONResponse(
                {
                    "session": session_id,
                    "context": context_view(upload_context),
                    "text": "I analysed your image. Tell me what to change; the edit will hold the "
                    "posture, lighting, camera and framing above.",
                    "cards": [card],
                    "recommended": reference.asset_id,
                }
            )
        client = _client()
        prompt = build_prompt(brief, shot, context=upload_context)
        request = GenerateRequest(
            prompt=prompt,
            num_images=max(1, min(count, 4)),
            images=(Upload("product_front", image.filename or "product.jpg", data),),
            size=size_for(SHOTS[shot][0]),
        )
        job = await client.generate(request)
    except (FaceRequested, PolicyViolation, BudgetExceeded, IdeogramError, ValueError) as error:
        return JSONResponse({"text": str(error), "cards": [], "error": True})
    session_id = uuid.uuid4().hex[:8]
    session = {
        "shot": shot,
        "brief": brief,
        "reference": data,
        "reference_id": reference.asset_id,
        "evaluations": {},
        "contexts": {reference.asset_id: upload_context},
    }
    STATE["sessions"][session_id] = session
    cards = await _deliver(
        job, client, parent=reference.asset_id, prompt=prompt, endpoint="generate", session=session
    )
    reply = _reply(
        session,
        cards,
        f"Generated {len(cards)} face-free {shot.replace('_', '-')} candidate(s)",
        client,
    )
    return JSONResponse({"session": session_id, "context": context_view(upload_context), **reply})


@app.post("/api/iterate")
async def iterate(
    session_id: str = Form(...),
    asset_id: str = Form(...),
    feedback: str = Form(...),
    mode: str = Form("auto"),
) -> JSONResponse:
    _load_env()
    session = STATE["sessions"].get(session_id)
    if session is None:
        raise HTTPException(404, "session expired; start again")
    store = _store()
    data = store.path_of(asset_id).read_bytes()
    lowered = feedback.lower()
    if mode == "auto":
        mode = "regenerate" if any(re.search(rf"\b{w}\b", lowered) for w in SCENE_WORDS) else "edit"
    try:
        check_face_free_brief(feedback)
        client = _client()
        if mode == "edit":
            intent = EditIntent(
                source_asset_id=asset_id,
                target_region="area the feedback names",
                defect=Defect(category="semantic", description=feedback, severity="major"),
                required_changes=[feedback],
                allowed_secondary_changes=["local shadows", "nearby fabric folds"],
            )
            context = await context_for(session, asset_id, data)
            posture = context.clauses("model", "composition")[:4]
            prompt = compile_edit_prompt(intent, context)
            if posture:
                prompt += " Keep the existing pose and framing: " + "; ".join(posture) + "."
            record = store.get(asset_id)
            if record.native_4k:
                refs = (
                    ()
                    if asset_id == session["reference_id"]
                    else (Upload("product", "product.jpg", session["reference"]),)
                )
                job = await client.precise_edit(
                    EditRequest(
                        prompt=prompt, image=Upload("source", "source.png", data), references=refs
                    )
                )
                verb = "Made a precise edit (everything else preserved)"
            else:
                aspect = nearest_aspect(record.facts.width, record.facts.height)
                job = await client.generate(
                    GenerateRequest(
                        prompt=prompt
                        + " Reproduce image 1 faithfully at higher resolution apart from the change.",
                        num_images=2,
                        size=size_for(aspect),
                        images=(Upload("source", "source.png", data),),
                    )
                )
                verb = (
                    f"Your image is {record.facts.width}x{record.facts.height}, below 4K, so precise edit "
                    f"is not allowed on it. I re-rendered it at 4K ({aspect}) with your change, using it as the base"
                )
        else:
            prompt = build_prompt(
                session["brief"],
                session["shot"],
                feedback,
                context=session["contexts"].get(session["reference_id"]),
            )
            job = await client.generate(
                GenerateRequest(
                    prompt=prompt,
                    num_images=2,
                    size=size_for(SHOTS[session["shot"]][0]),
                    images=(
                        Upload("product_front", "product.jpg", session["reference"]),
                        Upload("style", "chosen.png", data),
                    ),
                )
            )
            verb = "Generated 2 new candidates from your choice and feedback"
    except (FaceRequested, PolicyViolation, BudgetExceeded, IdeogramError, ValueError) as error:
        return JSONResponse({"text": str(error), "cards": [], "error": True})
    cards = await _deliver(
        job,
        client,
        parent=asset_id,
        prompt=prompt,
        endpoint="precise-edit" if mode == "edit" else "generate",
        session=session,
    )
    return JSONResponse(_reply(session, cards, verb, client))


@app.post("/api/analyse")
async def analyse_asset(session_id: str = Form(...), asset_id: str = Form(...)) -> dict[str, Any]:
    _load_env()
    session = STATE["sessions"].get(session_id)
    if session is None:
        raise HTTPException(404, "session expired; start again")
    context = await context_for(session, asset_id, _store().path_of(asset_id).read_bytes())
    return {
        "asset_id": asset_id,
        "context": context_view(context),
        "uncertain": context.uncertain(),
    }


@app.post("/api/approve")
def approve(asset_id: str = Form(...), note: str = Form("")) -> dict[str, Any]:
    store = _store()
    record = store.update(
        asset_id,
        approval="approved",
        notes=[*store.get(asset_id).notes, f"approved by a person: {note}".strip()],
    )
    exports = CAMPAIGN / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    target = exports / Path(record.path).name
    shutil.copyfile(store.path_of(asset_id), target)
    lineage = " → ".join(r.asset_id for r in reversed(store.lineage(asset_id)))
    return {
        "text": f"Approved and exported to {target}. Lineage: {lineage}. "
        "This is an AI-generated image, not a photograph."
    }


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Alpine Studio</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
:root{--bg:#0e1113;--bg2:#14181b;--panel:#191e22;--panel2:#20262b;--ink:#eef1f2;--mut:#8b979e;--line:#2a3238;--acc:#9fd3c7;--acc2:#5fa89a;--pass:#4cc38a;--fail:#ef6b5e;--unc:#e8b04b;--na:#5c676d;--r:16px}
@media (prefers-color-scheme:light){:root{--bg:#f3f1ed;--bg2:#ebe8e2;--panel:#fff;--panel2:#f6f4f0;--ink:#16191b;--mut:#6a7378;--line:#e1ddd5;--acc:#2f6f62;--acc2:#2f6f62}}
*{box-sizing:border-box}html,body{height:100%}[hidden]{display:none!important}
body{margin:0;background:radial-gradient(1200px 600px at 50% -200px,color-mix(in srgb,var(--acc) 12%,transparent),transparent),var(--bg);color:var(--ink);font:15px/1.55 Inter,system-ui,-apple-system,sans-serif;-webkit-font-smoothing:antialiased}
header{position:sticky;top:0;z-index:5;backdrop-filter:blur(14px);background:color-mix(in srgb,var(--bg) 78%,transparent);border-bottom:1px solid var(--line)}
.in{max-width:860px;margin:auto;display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;align-items:center;padding:14px 20px}
.brand{display:flex;align-items:center;gap:10px}.logo{width:28px;height:28px}
h1{font-size:15px;margin:0;font-weight:700;letter-spacing:.14em}.sub{font-size:11px;color:var(--mut);letter-spacing:.04em}
.tag{font-size:12px;color:var(--mut);display:flex;gap:12px;flex-wrap:wrap}.dot{display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:5px;background:var(--na)}.dot.ok{background:var(--pass);box-shadow:0 0 8px var(--pass)}
main{max-width:860px;margin:auto;padding:24px 20px 230px}
.msg{display:flex;gap:12px;margin:18px 0;animation:in .25s ease}@keyframes in{from{opacity:0;transform:translateY(6px)}}
.av{flex:0 0 30px;height:30px;border-radius:10px;background:linear-gradient(135deg,var(--acc),var(--acc2));color:#0e1113;display:grid;place-items:center;font-size:12px;font-weight:700}
.you{flex-direction:row-reverse}.you .av{background:var(--panel2);color:var(--mut)}
.bub{background:var(--panel);border:1px solid var(--line);border-radius:var(--r);padding:12px 16px;min-width:0;flex:1;box-shadow:0 1px 0 rgba(0,0,0,.15)}
.you .bub{flex:0 1 auto;max-width:80%;background:color-mix(in srgb,var(--acc) 14%,var(--panel));border-color:color-mix(in srgb,var(--acc) 30%,var(--line))}
.err .bub{border-color:var(--fail);background:color-mix(in srgb,var(--fail) 10%,var(--panel))}
.hero{text-align:center;padding:60px 10px 20px}.hero h2{font-size:30px;margin:0 0 8px;font-weight:700;letter-spacing:-.02em}.hero p{color:var(--mut);margin:0 auto;max-width:520px}
.steps{display:flex;gap:10px;justify-content:center;flex-wrap:wrap;margin-top:22px}.steps div{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:10px 14px;font-size:13px;color:var(--mut)}.steps b{color:var(--ink);display:block;font-size:13px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:14px;margin-top:12px}
.card{border:1px solid var(--line);border-radius:14px;overflow:hidden;background:var(--bg2);transition:transform .15s,border-color .15s}.card:hover{transform:translateY(-2px)}
.card.rec{border-color:var(--acc)}.card.sel{box-shadow:0 0 0 2px var(--acc)}
.card .ph{position:relative}.card img{width:100%;display:block;cursor:zoom-in}
.pill{position:absolute;top:8px;left:8px;background:var(--acc);color:#0e1113;font-size:11px;font-weight:600;padding:3px 8px;border-radius:999px}
.card .meta{padding:10px 12px;font-size:12px}.id{font-weight:600;font-size:13px}.mutd{color:var(--mut)}
.gates{display:flex;flex-wrap:wrap;gap:4px;margin:8px 0}
.badge{display:inline-flex;align-items:center;gap:4px;font-size:10.5px;font-weight:500;padding:2px 7px;border-radius:999px;background:var(--panel2);color:var(--ink);border:1px solid var(--line)}
.badge::before{content:"";width:6px;height:6px;border-radius:50%;background:var(--na)}
.badge.PASS::before{background:var(--pass)}.badge.FAIL::before{background:var(--fail)}.badge.UNCERTAIN::before{background:var(--unc)}
.badge.FAIL{border-color:color-mix(in srgb,var(--fail) 50%,var(--line))}
.next{display:inline-block;font-size:11px;padding:2px 8px;border-radius:6px;background:var(--panel2);color:var(--mut)}
details{margin-top:6px}summary{cursor:pointer;color:var(--mut)}.issues{margin:6px 0 0;padding-left:16px;color:var(--mut)}
button{border:1px solid var(--line);background:var(--panel2);color:var(--ink);border-radius:10px;padding:7px 12px;font:500 13px Inter,system-ui,sans-serif;cursor:pointer;transition:background .15s,border-color .15s}
button:hover{border-color:var(--acc)}button.pri{background:var(--acc);color:#0e1113;border-color:var(--acc)}button:disabled{opacity:.4;cursor:default}
.row{display:flex;gap:6px;flex-wrap:wrap;margin-top:10px}
footer{position:fixed;bottom:0;left:0;right:0;padding:0 16px 18px;background:linear-gradient(transparent,var(--bg) 30%)}
.composer{max-width:820px;margin:auto;background:var(--panel);border:1px solid var(--line);border-radius:20px;padding:10px;box-shadow:0 12px 40px rgba(0,0,0,.35)}
.ctl{display:flex;gap:8px;flex-wrap:wrap;align-items:center;padding:4px}
.seg{display:inline-flex;background:var(--bg2);border:1px solid var(--line);border-radius:10px;padding:2px}
.seg label{font-size:12px;padding:5px 10px;border-radius:8px;cursor:pointer;color:var(--mut)}.seg input{display:none}.seg input:checked+span{color:var(--ink)}.seg label:has(input:checked){background:var(--panel2);color:var(--ink)}
.attach{display:inline-flex;align-items:center;gap:8px;border:1px dashed var(--line);border-radius:10px;padding:5px 10px;cursor:pointer;font-size:12px;color:var(--mut)}.attach:hover{border-color:var(--acc);color:var(--ink)}
.attach img{width:28px;height:28px;object-fit:cover;border-radius:6px;display:none}.attach.has img{display:block}
#file{display:none}
select{border:1px solid var(--line);background:var(--bg2);color:var(--ink);border-radius:10px;padding:6px 8px;font:500 12px Inter,system-ui,sans-serif}
.inrow{display:flex;gap:8px;align-items:flex-end;padding:4px}
textarea{flex:1;border:0;background:transparent;color:var(--ink);padding:8px;font:15px Inter,system-ui,sans-serif;resize:none;min-height:44px;max-height:160px;outline:none}
#send{border-radius:12px;padding:10px 16px}
.chip{font-size:12px;color:var(--mut)}
.working{display:flex;align-items:center;gap:10px;color:var(--mut);margin:14px 0 14px 42px;font-size:13px}
.spin{width:14px;height:14px;border:2px solid var(--line);border-top-color:var(--acc);border-radius:50%;animation:sp 1s linear infinite}@keyframes sp{to{transform:rotate(360deg)}}
table.ctx{width:100%;border-collapse:collapse;font-size:12.5px;margin-top:8px}table.ctx td{border-bottom:1px solid var(--line);padding:5px 6px;vertical-align:top}table.ctx td:first-child{color:var(--acc);font-weight:600;text-transform:capitalize;white-space:nowrap}
.st{font-size:10px;padding:1px 6px;border-radius:999px;background:var(--panel2);color:var(--mut)}.st.measured{color:var(--acc)}
dialog{border:0;padding:0;background:transparent;max-width:96vw}dialog::backdrop{background:rgba(0,0,0,.8)}dialog img{max-width:96vw;max-height:92vh;display:block;border-radius:10px}
@media (max-width:560px){.hero h2{font-size:24px}.you .bub{max-width:100%}}
</style></head><body>
<header><div class="in"><div class="brand"><svg class="logo" viewBox="0 0 32 32"><path d="M2 27 12 9l5 8 4-6 9 16Z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" style="color:var(--acc)"/></svg><div><h1>ALPINE STUDIO</h1><div class="sub">Face-free technical apparel photography · Ideogram 4.6</div></div></div><span class="tag" id="st">checking…</span></div></header>
<main id="chat"><div class="hero" id="hero"><h2>Start from one image.</h2><p>Upload a product or photo. The studio analyses posture, light and camera first, then generates or edits in native 4K, checks every quality gate, and waits for your approval.</p>
<div class="steps"><div><b>1 · Analyse</b>context lock</div><div><b>2 · Generate</b>face-free 4K</div><div><b>3 · Critique</b>8 quality gates</div><div><b>4 · Iterate</b>precise edits</div><div><b>5 · Approve</b>you decide</div></div></div></main>
<footer><div class="composer">
<div class="ctl" id="startctl"><label class="attach" id="attach"><img id="prev" alt=""><span id="attname">＋ Attach image</span><input type="file" id="file" accept="image/png,image/jpeg,image/webp"></label>
<select id="action"><option value="generate">Generate from it</option><option value="analyse">Analyse, then edit</option></select>
<select id="shot"><option value="ecommerce">Ecommerce · 4:5</option><option value="in_situ">In-situ · 3:2</option><option value="editorial">Editorial · 4:5</option></select>
<select id="count"><option value="1">1 candidate</option><option value="2" selected>2 candidates</option><option value="3">3 candidates</option><option value="4">4 candidates</option></select></div>
<div class="ctl" id="iterctl" hidden><span class="chip" id="selinfo"></span>
<select id="mode"><option value="auto">Studio decides</option><option value="edit">Precise edit</option><option value="regenerate">New candidates</option></select>
<button id="new">New start</button></div>
<div class="inrow"><textarea id="txt" rows="1" placeholder="Describe the shot: relaxed stance, hands at sides, autumn drop…"></textarea><button class="pri" id="send">Send ↑</button></div>
</div></footer>
<dialog id="zoom" onclick="this.close()"><img id="zimg"></dialog>
<script>
const $=id=>document.getElementById(id),chat=$('chat');let session=null,selected=null;
const esc=s=>String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function msg(who,html,cls=''){const h=document.getElementById('hero');if(h)h.remove();const d=document.createElement('div');d.className='msg '+cls;d.innerHTML=`<div class="av">${who==='you'?'Y':'A'}</div><div class="bub">${html}</div>`;chat.appendChild(d);d.scrollIntoView({behavior:'smooth',block:'end'});return d}
function working(t){const h=document.getElementById('hero');if(h)h.remove();const w=document.createElement('div');w.className='working';w.innerHTML='<span class="spin"></span>'+esc(t);chat.appendChild(w);w.scrollIntoView({block:'end'});return w}
function badges(g){return Object.entries(g).map(([k,v])=>`<span class="badge ${v}" title="${k}">${k.replace(/_/g,' ')}</span>`).join('')}
function select(id,card){selected=id;document.querySelectorAll('.card').forEach(c=>c.classList.toggle('sel',c.dataset.id===id));$('startctl').hidden=true;$('iterctl').hidden=false;$('selinfo').textContent='Working on '+id;$('txt').placeholder='Feedback on '+id+', e.g. "add the chest logo back" or "move to a snowy ridge"'}
function ctxTable(title,c){const rows=Object.entries(c).map(([s,items])=>items.map((it,i)=>`<tr><td>${i?'':s}</td><td>${esc(it[0])}</td><td>${esc(it[1])}</td><td><span class="st ${it[2]}">${it[2]}</span></td></tr>`).join('')).join('');
 msg('agent',`<b>${esc(title)}</b><div class="chip">Photographic Context Lock: what every edit must stay consistent with. measured = computed from pixels, observed/inferred = the vision model.</div><table class="ctx">${rows}</table>`)}
function render(r){if(r.error){msg('agent',esc(r.text),'err');return}
 if(r.context)ctxTable('Analysis of your image',r.context);
 const d=msg('agent',esc(r.text)+`<div class="chip">Budget left: $${r.budget?r.budget.remaining.toFixed(2):'?'} of $${r.budget?r.budget.limit:'?'}</div><div class="grid"></div>`);const g=d.querySelector('.grid');
 r.cards.forEach(c=>{const e=document.createElement('div');e.className='card'+(c.id===r.recommended?' rec':'');e.dataset.id=c.id;
  e.innerHTML=`<div class="ph"><img src="${c.url}" loading="lazy">${c.id===r.recommended?'<span class="pill">Recommended</span>':''}</div><div class="meta"><div class="id">${c.id}</div><div class="mutd">${c.size}</div><div class="gates">${badges(c.gates)}</div><span class="next">next · ${c.decision.replace(/_/g,' ')}</span>${c.summary?`<div class="mutd" style="margin-top:6px">${esc(c.summary)}</div>`:''}${c.issues.length?`<details><summary>${c.issues.length} issue(s)</summary><ul class="issues">${c.issues.map(i=>`<li><b>${i.gate.replace(/_/g,' ')}</b> ${i.verdict}: ${esc(i.text)}</li>`).join('')}</ul></details>`:''}<div class="row"></div></div>`;
  e.querySelector('img').onclick=()=>{$('zimg').src=c.url;$('zoom').showModal()};
  const row=e.querySelector('.row');const add=(t,f,p)=>{const b=document.createElement('button');b.textContent=t;if(p)b.className='pri';b.onclick=f;row.appendChild(b)};
  add('Choose',()=>select(c.id),c.id===r.recommended);
  add('Analyse',async()=>{const fd=new FormData();fd.append('session_id',session);fd.append('asset_id',c.id);const w=working('Analysing '+c.id+'…');const a=await post('/api/analyse',fd);w.remove();if(a.context)ctxTable('Analysis of '+c.id,a.context)});
  if(c.fix)add('Fix it',()=>{select(c.id);$('mode').value='edit';send(c.fix)});
  add('Approve',()=>approveIt(c.id));g.appendChild(e)});
 if(r.recommended)select(r.recommended)}
async function post(url,fd){const res=await fetch(url,{method:'POST',body:fd});if(!res.ok){const t=await res.text();return{error:true,text:t}}return res.json()}
async function send(text){text=(text??$('txt').value).trim();$('txt').value='';$('send').disabled=true;
 try{if(!session){const f=$('file').files[0];if(!f){msg('agent','Attach a product image first.','err');return}
  msg('you',`<img src="${URL.createObjectURL(f)}" style="max-width:180px;border-radius:10px;display:block;margin-bottom:6px">${esc(text||'(no brief)')}<div class="chip">${$('action').selectedOptions[0].text} · ${$('shot').selectedOptions[0].text}</div>`,'you');
  const fd=new FormData();fd.append('image',f);fd.append('brief',text);fd.append('shot',$('shot').value);fd.append('count',$('count').value);fd.append('action',$('action').value);
  const w=working('Analysing your image (posture, lighting, camera, garment), compiling a face-free prompt, quoting, generating at 4K and checking every gate… (a minute or two)');const r=await post('/api/start',fd);w.remove();if(r.session)session=r.session;render(r)}
 else{if(!text)return;msg('you',esc(text),'you');const fd=new FormData();fd.append('session_id',session);fd.append('asset_id',selected);fd.append('feedback',text);fd.append('mode',$('mode').value);$('mode').value='auto';
  const w=working('Working on '+selected+'…');const r=await post('/api/iterate',fd);w.remove();render(r)}}
 finally{$('send').disabled=false}}
async function approveIt(id){if(!confirm('Approve '+id+' for delivery?'))return;const fd=new FormData();fd.append('asset_id',id);const r=await post('/api/approve',fd);msg('you','Approve '+id,'you');msg('agent',esc(r.text))}
$('send').onclick=()=>send();$('file').onchange=()=>{const f=$('file').files[0];if(!f)return;$('prev').src=URL.createObjectURL(f);$('attach').classList.add('has');$('attname').textContent=f.name.length>22?f.name.slice(0,20)+'…':f.name};$('txt').oninput=e=>{e.target.style.height='auto';e.target.style.height=Math.min(e.target.scrollHeight,160)+'px'};$('txt').onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send()}};
$('new').onclick=()=>{session=null;selected=null;$('startctl').hidden=false;$('iterctl').hidden=true;$('txt').placeholder='Brief for a new start';msg('agent','Starting over. Attach a product image and write a brief.')};
fetch('/api/status').then(r=>r.json()).then(s=>{$('st').innerHTML=`<span><i class="dot ${s.ideogram?'ok':''}"></i>Ideogram 4.6</span><span><i class="dot ${s.critic?'ok':''}"></i>Critic ${s.critic?'Nemotron':'off'}</span><span>$${s.budget.remaining.toFixed(2)} of $${s.budget.limit}</span>`;if(!s.ideogram)msg('agent','<b>IDEOGRAM_API_KEY is not set in .env.</b>','err');return;
 msg('agent','Attach one product image, choose the shot, and write a brief. Every image is face-free and AI-generated. I pick the strongest candidate and propose the next step; you choose, give feedback, and approve.'+(s.ideogram?'':'<br><b>IDEOGRAM_API_KEY is not set in .env.</b>'))});
</script></body></html>"""


def main() -> None:
    import uvicorn

    _load_env()
    port = int(os.environ.get("ALPINE_PORT", "8765"))
    print(f"Alpine Studio: http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
