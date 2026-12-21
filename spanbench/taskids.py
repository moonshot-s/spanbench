"""Build and parse SpanBench task IDs.

CC-k{K}-{regime}-{slug}-{NNN} identifies code tasks. DC-a and DC-b use
{family}-{regime}-{slug}-{NNN} for prose infilling and renames, with the
mention count in metadata. IX-{tag}-{slug}-{NNN} identifies variants.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Each supported gap count divides the eight-slot budget evenly.
VALID_K: tuple[int, ...] = (1, 2, 4, 8)

# Distance groups in increasing order.
REGIMES: tuple[str, ...] = ("near", "mid", "far")

FAMILIES: tuple[str, ...] = ("CC", "DC-a", "DC-b", "IX")

_SLUG_RE = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*$")

_CC_RE = re.compile(
    r"^CC-k(?P<k>\d+)-(?P<regime>[a-z]+)-(?P<slug>[a-z0-9_]+)-(?P<index>\d{3,})$"
)
_DC_RE = re.compile(
    r"^DC-(?P<variant>[ab])-(?P<regime>[a-z]+)-(?P<slug>[a-z0-9_]+)-(?P<index>\d{3,})$"
)
_IX_RE = re.compile(r"^IX-(?P<tag>[a-z0-9_]+)-(?P<slug>[a-z0-9_]+)-(?P<index>\d{3,})$")


class TaskIdError(ValueError):
    """A task ID or one of its fields is invalid."""


@dataclass(frozen=True)
class TaskId:
    """A parsed task id. `raw` round-trips back to the original string."""

    raw: str
    family: str  # "CC" | "DC-a" | "DC-b" | "IX"
    slug: str
    index: int
    k: int | None = None  # CC only
    regime: str | None = None  # CC, DC-a, DC-b
    tag: str | None = None  # IX only

    @property
    def is_appendix(self) -> bool:
        return self.family == "IX"

    @property
    def track(self) -> str:
        """Coarse track label used for grouping in report.py."""
        return (
            "code" if self.family == "CC" else ("appendix" if self.family == "IX" else "prose")
        )


def slugify(text: str) -> str:
    """Create a lowercase slug for a task ID."""
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    s = re.sub(r"_+", "_", s)
    if not s:
        raise TaskIdError(f"cannot slugify {text!r} into a non-empty slug")
    return s


def make_task_id(
    family: str,
    *,
    slug: str,
    index: int,
    k: int | None = None,
    regime: str | None = None,
    tag: str | None = None,
) -> str:
    """Validate the fields and assemble a task ID."""
    if family not in FAMILIES:
        raise TaskIdError(f"unknown family {family!r}; expected one of {FAMILIES}")
    slug = slug if _SLUG_RE.match(slug) else slugify(slug)
    if index < 0:
        raise TaskIdError(f"index must be non-negative, got {index}")
    idx = f"{index:03d}"

    if family == "CC":
        if k is None:
            raise TaskIdError("CC ids require k")
        if k not in VALID_K:
            raise TaskIdError(f"k={k} not in VALID_K={VALID_K}")
        if regime not in REGIMES:
            raise TaskIdError(f"regime={regime!r} not in {REGIMES}")
        return f"CC-k{k}-{regime}-{slug}-{idx}"

    if family in ("DC-a", "DC-b"):
        if regime not in REGIMES:
            raise TaskIdError(f"regime={regime!r} not in {REGIMES}")
        return f"{family}-{regime}-{slug}-{idx}"

    # IX
    if not tag:
        raise TaskIdError("IX ids require a tag (e.g. 'partialmask', 'chain')")
    tag = tag if _SLUG_RE.match(tag) else slugify(tag)
    return f"IX-{tag}-{slug}-{idx}"


def parse_task_id(raw: str) -> TaskId:
    """Inverse of `make_task_id`. Raises TaskIdError on anything unrecognized."""
    if m := _CC_RE.match(raw):
        k = int(m["k"])
        if k not in VALID_K:
            raise TaskIdError(f"{raw!r}: k={k} not in VALID_K={VALID_K}")
        if m["regime"] not in REGIMES:
            raise TaskIdError(f"{raw!r}: unknown regime {m['regime']!r}")
        return TaskId(
            raw=raw, family="CC", slug=m["slug"], index=int(m["index"]), k=k, regime=m["regime"]
        )

    if m := _DC_RE.match(raw):
        if m["regime"] not in REGIMES:
            raise TaskIdError(f"{raw!r}: unknown regime {m['regime']!r}")
        return TaskId(
            raw=raw,
            family=f"DC-{m['variant']}",
            slug=m["slug"],
            index=int(m["index"]),
            regime=m["regime"],
        )

    if m := _IX_RE.match(raw):
        return TaskId(raw=raw, family="IX", slug=m["slug"], index=int(m["index"]), tag=m["tag"])

    raise TaskIdError(f"unparseable task id: {raw!r}")
