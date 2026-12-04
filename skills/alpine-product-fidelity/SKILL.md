---
name: alpine-product-fidelity
description: Critique an Alpine Studio candidate against the Beta Jacket Fidelity Contract with PASS, FAIL, UNCERTAIN or NOT_APPLICABLE per criterion. Use for every candidate and revision before approval.
---

# alpine-product-fidelity

The critic is independent: it never sees the prompt's intent as evidence, only the pixels and the
contract. Call `evaluation_criteria(shot)` and answer every item.

## Verdicts

- **PASS**: you can see it, and it matches the contract.
- **FAIL**: you can see it, and it is wrong. Say exactly what is wrong and where, and write the
  smallest `fix` that repairs it ("precise edit: change only the left pocket zip to dark navy").
- **UNCERTAIN**: you cannot tell at this size or angle (occluded, too small, motion blur). Never
  round UNCERTAIN up to PASS; on a critical criterion it blocks approval.
- **NOT_APPLICABLE**: the shot cannot show it (the back on a front view).

## What to look at, in order

1. Colour block: bone/off-white yoke, shoulders, sleeves and hood; sage lower front panel; the
   horizontal boundary across the chest.
2. Hardware: dark navy centre zip with chin guard; two vertical, slightly angled navy pocket zips.
3. Logo: small pale blue bird on the wearer's left chest only. Any other mark or text is a FAIL.
4. Construction: cuff tabs, hem drawcord, regular fit at the upper hip, articulated sleeves.
5. Identity, anatomy (hands, fingers, both gloves when gloved), and the shot's brand rules.

Record with `evaluate_candidate`, naming the evaluator honestly (the critic model, or
`manual review`). Pixel measurements are added by code and override you.
