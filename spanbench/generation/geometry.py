"""Measure the distance between marked spans in source characters.

The distance group uses the extent from the start of the first span to
the end of the last. It does not specify tokenizer or attention boundaries.
"""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass

Span = tuple[int, int]


@dataclass(frozen=True)
class DistanceBins:
    """Inclusive upper limits in characters for the near and mid groups."""

    near: int = 40
    mid: int = 200

    def classify(self, extent: int) -> str:
        if extent <= self.near:
            return "near"
        if extent <= self.mid:
            return "mid"
        return "far"


DEFAULT_BINS = DistanceBins()


@dataclass(frozen=True)
class SpanGeometry:
    """Span lengths, gaps and total extent for a set of sites."""

    k: int
    span_lens: list[int]  # char length of each site
    gaps: list[int]  # char gap between consecutive sites (end -> start)
    line_gaps: list[int]  # line-number gap between consecutive sites
    extent: int  # last end - first start
    min_gap: int
    max_gap: int
    median_gap: float
    regime: str

    def as_meta(self) -> dict:
        return asdict(self)


def _line_of(source: str, offset: int) -> int:
    return source.count("\n", 0, offset) + 1


def measure(source: str, sites: list[Span], bins: DistanceBins = DEFAULT_BINS) -> SpanGeometry:
    """Sort the spans by position and measure their lengths and distances."""
    if not sites:
        raise ValueError("cannot measure an empty site set")
    ordered = sorted(sites)
    span_lens = [e - s for s, e in ordered]
    gaps = [ordered[i + 1][0] - ordered[i][1] for i in range(len(ordered) - 1)]
    line_gaps = [
        _line_of(source, ordered[i + 1][0]) - _line_of(source, ordered[i][1])
        for i in range(len(ordered) - 1)
    ]
    extent = ordered[-1][1] - ordered[0][0]
    # A single site has no consecutive gaps.
    return SpanGeometry(
        k=len(ordered),
        span_lens=span_lens,
        gaps=gaps,
        line_gaps=line_gaps,
        extent=extent,
        min_gap=min(gaps) if gaps else 0,
        max_gap=max(gaps) if gaps else 0,
        median_gap=float(statistics.median(gaps)) if gaps else 0.0,
        regime=bins.classify(extent),
    )


def stratify(items, key, *, per_stratum: int, regimes=("near", "mid", "far")):
    """Keep at most per_stratum items per distance group in input order."""
    out: dict[str, list] = {r: [] for r in regimes}
    for item in items:
        r = key(item)
        if r in out and len(out[r]) < per_stratum:
            out[r].append(item)
    return out
