---
name: alpine-retouching
description: Repair one named defect on an Alpine Studio candidate with Ideogram 4.6 precise edit, keeping everything else. Use when evaluate_candidate returns revise.
---

# alpine-retouching

One defect per edit. A precise edit keeps the source's exact size, so the 4K master stays 4K.

1. Take the `fix` from the blocking finding.
2. Write the instruction as: what changes, then what stays. "Change only the backdrop and floor to
   light warm grey #E9E4DF. Keep the man, the jacket, its colours, logo and zips unchanged."
   Exact hex values hold best.
3. When the defect is local, pass `regions` (boxes as fractions of the frame) so everything else is
   masked as protected; code measures drift in the protected area afterwards (threshold 4.0).
4. Pass a product reference in `reference_refs` when the fix restores a product detail.
5. Critique the revision like a new candidate. If drift is over threshold or a new defect appears,
   revise from the original asset, not from the failed revision.

Never use an edit to change the garment's design, add a logo, or alter the model's face.
