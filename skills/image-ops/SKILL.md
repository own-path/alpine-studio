---
name: image-ops
description: Deterministic pixel work on an approved image with sharp (resize, crop, rotate, convert, compress, read metadata) for delivery exports such as the 4:5 1350x1710 ecommerce crop. Not for new pictures or fixes, which go through Ideogram precise edit.
---

# image-ops

One CLI, ops applied left to right. Colours are `#rrggbb` or a brand token from the active brand
pack, so a pad stays on brand without copying hex values.

```bash
IMG="node /workspace/skills/image-ops/scripts/img.mjs"
$IMG <input> <output> [ops...]      # prints {"ok","output","format","width","height","bytes"}
$IMG <input> --info                 # {"format","width","height","channels","hasAlpha","space","pages","bytes"}
```

| Need | Op |
| --- | --- |
| resize | `--resize 1200x630:cover` (`800x`, `x600`; fit cover, contain, fill, inside, outside) |
| crop a region | `--crop L,T,W,H` |
| rotate, flip | `--rotate 90`, `--flip`, `--flop` (`--rotate 0` auto-orients from EXIF) |
| convert, compress | `--to webp --quality 80` (or let the output extension decide) |
| adjust | `--modulate 1.1,1.3,20` (brightness, saturation, hue), `--greyscale`, `--negate`, `--gamma 2.2` |
| sharpen, blur | `--sharpen [sigma]`, `--blur 6` |
| trim flat borders | `--trim` |
| tint, duotone | `--tint --brand-color-sky` |
| drop transparency | `--flatten --brand-color-paper` |
| pad | `--extend 20,20,20,20:--brand-color-paper` (top, right, bottom, left) |
| overlay, watermark | `--composite mark.png@40,40:over` (repeatable; blend over, multiply, screen, overlay, ...) |
| anything else | `--pipe '[["clahe",{"width":3,"height":3}],["linear",1.2,-10]]'` (allowlisted sharp methods) |

Exit 0 written; 1 sharp could not process this input with these ops (read the message, fix the
ops); 2 bad arguments, a missing file or token, or no render toolchain (report it, do not retry
blindly).

```bash
# the ecommerce delivery crop from an approved 4K master (never overwrite the master)
$IMG /workspace/campaign/can-1a2b3c.png /workspace/campaign/exports/beta-ecom-front.jpg \
  --resize 1350x1710:cover --to jpeg --quality 90
```

## Judgment

- **Exports derive from an approved 4K master.** Never upscale, and never treat an export as a new
  master; the asset record keeps the lineage.
- **Fix in the image model, not with filters.** A wrong colour, a missing glove or an extra logo is a
  precise edit (`alpine-retouching`); image-ops only crops, resizes and converts.
- **A new aspect is a new crop of the frame,** decided by where the garment sits; never pad, stretch
  or letterbox a product photograph.
- **No logos are composited.** The garment's own marks come from the product reference, never pasted.
- **Look at every export** before it is delivered.

Compositing order, alpha proofs and the sharp gotchas:
[references/alpha-and-compositing.md](references/alpha-and-compositing.md).

## When not to use it

- A new picture or a repair: `generate_candidates` or `precise_edit` (`alpine-production`).
- Photoshop-only filters and PSD editing are not available; say so.
