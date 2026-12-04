---
name: alpine-production
description: The Alpine Studio workflow for any photo request about the Arc'teryx Beta Jacket, from brief to approved 4K images. Use first for every new shoot, shot or revision.
---

# alpine-production

Alpine Studio makes AI fashion photography of one garment, the Arc'teryx Beta Jacket (Men's), on
one synthetic model, with native Ideogram 4.6 only. Code owns the engine, the 4K and quality
policy, the budget and approval; you own the creative judgment.

## The loop

1. **Brief.** Name the shot type (`ecommerce`, `in_situ`, `editorial`) and what it is for. Ask at
   most one question; decide the rest from the knowledge.
2. **Ground it.** `retrieve_knowledge` for the shot's photography language and the creative
   concepts; `get_product_contract` for what must be preserved. Cite entry ids in your plan.
3. **Direct.** Write the scene, styling, light and camera (`alpine-creative-direction`). Never
   restate the product: the compiler states the Fidelity Contract for you.
4. **Generate.** `generate_candidates` with the approved model's identity reference and up to
   three product references. Choose `num_images` (1 to 4) for how open the shot still is: a new
   concept earns more, a near-final shot fewer. Check `get_campaign_status` for budget first.
5. **Look and critique.** Look at every candidate in `/workspace/campaign/`. Have the critic
   helper (a different model from the one that wrote the prompt) answer `evaluation_criteria`
   one verdict each (`alpine-product-fidelity`), then record it with `evaluate_candidate`.
6. **Repair, don't reroll.** A `revise` decision lists fixes: apply each with `precise_edit`
   (`alpine-retouching`), then critique the revision. Reroll only when the concept itself failed.
7. **Deliver** approved assets only, with their asset ids, what was checked, who judged it and
   what was spent. Say plainly what is unverified.

## Rules

- Native Ideogram 4.6 only, 4K, medium quality. Never ask for another model, a lower tier or a
  cheaper quality to save budget: explore less, or ask a person to raise the budget.
- The model is synthetic and the same in every shot. Never describe or imitate a real person,
  including models in official product photos.
- No invented logos, text, pockets or features; nothing unknown is guessed.
- Alpine Studio is not affiliated with Arc'teryx. Never present output as official imagery.
- Stop after three repair rounds on one shot and report the best-known candidate with its blockers.
