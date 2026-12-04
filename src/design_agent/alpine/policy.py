"""The one production policy every generative image request passes through.

Agents never choose the model, endpoint, resolution tier or quality: they are fixed here and
re-checked at the HTTP boundary (`ideogram.IdeogramClient._post`). Agents choose only what is
creative: the prompt, the references, the candidate count and, when it matters, the aspect ratio.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Final

BASE_URL: Final = "https://api.ideogram.ai"
GENERATE_PATH: Final = "/v2/image/generate/ideogram-4-6"
PRECISE_EDIT_PATH: Final = "/v2/image/precise-edit/ideogram-4-6"
POLL_PATH: Final = "/v2/generations/{generation_id}"
#: The only paths this application may POST to. Anything else (auto routing, other models,
#: other providers) is refused before a byte leaves the host.
ALLOWED_POST_PATHS: Final = frozenset({GENERATE_PATH, PRECISE_EDIT_PATH})

#: Documented limits (developer.ideogram.ai, Generate / Precise Edit with Ideogram 4.6).
MAX_SOURCE_IMAGES: Final = 5
MAX_SOURCES_WITH_MASK: Final = 4  # the base plus at most three references
MAX_EDIT_REFERENCES: Final = 4
MAX_EDIT_REFERENCES_WITH_MASK: Final = 3
MAX_GENERATE_UPLOAD_BYTES: Final = 25 * 1024 * 1024
MAX_EDIT_UPLOAD_BYTES: Final = 50 * 1024 * 1024
ALLOWED_MEDIA: Final = frozenset({"image/jpeg", "image/png", "image/webp"})
MAX_ASPECT: Final = Fraction(6, 1)
#: Above 2048x2048 total pixels Ideogram renders and bills at the 4K tier.
FOUR_K_MIN_PIXELS: Final = 2048 * 2048 + 1
FOUR_K_MAX_PIXELS: Final = 4096 * 4096
#: Bounded agent choice: at most this many candidates in one request. Larger explorations are
#: split into several bounded requests by the caller, never silently truncated.
MAX_CANDIDATES_PER_REQUEST: Final = 4


class PolicyViolation(ValueError):
    """A request that breaks the production policy. Safe to show the agent."""


@dataclass(frozen=True)
class ProductionPolicy:
    provider: str = "ideogram"
    model: str = "ideogram-4-6"
    resolution_tier: str = "4k"
    default_size: str = "auto_4k"
    quality: str = "medium"
    use_async: bool = True
    magic_prompt: str = "off"  # product-sensitive work keeps our wording

    def generate_fields(
        self, *, num_images: int, size: str | None, masked: bool, magic_prompt: str | None = None
    ) -> dict[str, str]:
        """The fixed multipart fields for a generate request. `size` is omitted with a mask:
        the output inherits the base image's dimensions."""
        check_candidates(num_images)
        fields = {
            "quality": self.quality,
            "num_images": str(num_images),
            "async": "true" if self.use_async else "false",
            "magic_prompt": magic_prompt or self.magic_prompt,
        }
        if not masked:
            fields["size"] = size or self.default_size
        return fields

    def edit_fields(self, *, num_images: int) -> dict[str, str]:
        check_candidates(num_images)
        return {
            "quality": self.quality,
            "num_images": str(num_images),
            "async": "true" if self.use_async else "false",
        }


POLICY: Final = ProductionPolicy()


def check_candidates(num_images: int) -> None:
    if not isinstance(num_images, int) or isinstance(num_images, bool):
        raise PolicyViolation("candidate count must be a whole number.")
    if not 1 <= num_images <= MAX_CANDIDATES_PER_REQUEST:
        raise PolicyViolation(
            f"candidate count must be 1-{MAX_CANDIDATES_PER_REQUEST} per request; split a larger "
            "exploration into several requests."
        )


#: Named shapes compile to exact 4K-tier sizes (multiples of 32, at most 4096x4096 pixels).
FOUR_K_SIZES: Final = {
    "1:1": "4096x4096",
    "4:5": "3648x4576",
    "5:4": "4576x3648",
    "3:4": "3520x4704",
    "4:3": "4704x3520",
    "2:3": "3328x4992",
    "3:2": "4992x3328",
    "9:16": "3072x5440",
    "16:9": "5440x3072",
}


def size_for(aspect_ratio: str | None) -> str:
    """The `size` field for an aspect requirement: `auto_4k` when the model may choose."""
    if not aspect_ratio or aspect_ratio == "auto":
        return POLICY.default_size
    try:
        size = FOUR_K_SIZES[aspect_ratio]
    except KeyError:
        raise PolicyViolation(
            f"aspect ratio {aspect_ratio!r} is not one of {sorted(FOUR_K_SIZES)} or 'auto'."
        ) from None
    check_four_k(*parse_size(size))
    return size


def parse_size(value: str) -> tuple[int, int]:
    try:
        w, h = value.lower().split("x")
        return int(w), int(h)
    except ValueError:
        raise PolicyViolation(f"size {value!r} is not WIDTHxHEIGHT.") from None


def check_four_k(width: int, height: int) -> None:
    """A native 4K-tier frame: sides multiples of 32, total in the 4K band, aspect within 6:1."""
    if width % 32 or height % 32:
        raise PolicyViolation(f"{width}x{height}: both sides must be multiples of 32.")
    if not FOUR_K_MIN_PIXELS <= width * height <= FOUR_K_MAX_PIXELS:
        raise PolicyViolation(f"{width}x{height} is not in the native 4K tier.")
    if Fraction(max(width, height), min(width, height)) > MAX_ASPECT:
        raise PolicyViolation(f"{width}x{height}: aspect ratio beyond 6:1.")


def is_four_k(width: int, height: int) -> bool:
    """Whether real pixel dimensions meet the 4K production contract (more than 2048x2048 total)."""
    return width * height >= FOUR_K_MIN_PIXELS
