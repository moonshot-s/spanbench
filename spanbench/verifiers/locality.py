"""Measure unintended changes outside the marked character ranges.

SequenceMatcher aligns words and punctuation. Count each deleted or replaced
protected token and each insertion between protected tokens. At a document
edge, count an insertion if the adjacent token is protected. Ignore insertions
next to targets. Divide by the original protected token count and cap at one.
Return zero if there are no protected tokens.

Whitespace is absent from the token stream. A zero score does not establish
an exact match to the intended document.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class Token:
    text: str
    start: int  # char offset, inclusive
    end: int  # char offset, exclusive


def count_surface(text: str, surface: str) -> int:
    """Count whole-word occurrences using the same boundaries as the rename builder."""
    return len(re.findall(rf"(?<!\w){re.escape(surface)}(?!\w)", text))


def tokenize(text: str) -> list[Token]:
    return [Token(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


def _overlaps(tok: Token, spans: list[tuple[int, int]]) -> bool:
    return any(tok.start < e and tok.end > s for s, e in spans)


@dataclass
class UCRResult:
    ucr: float
    n_outside: int
    n_changed_outside: int
    n_boundary_insertions_forgiven: int
    changed_outside_tokens: list[str]  # for failure-analysis transcripts


def ucr(original: str, edited: str, target_spans: list[tuple[int, int]]) -> UCRResult:
    """Compare the full documents using half-open target offsets in the original text."""
    orig_toks = tokenize(original)
    edit_toks = tokenize(edited)

    outside = [not _overlaps(t, target_spans) for t in orig_toks]
    n_outside = sum(outside)
    if n_outside == 0:
        return UCRResult(0.0, 0, 0, 0, [])

    sm = difflib.SequenceMatcher(
        a=[t.text for t in orig_toks],
        b=[t.text for t in edit_toks],
        autojunk=False,
    )

    changed = 0
    forgiven = 0
    changed_tokens: list[str] = []

    for op, i1, i2, _j1, _j2 in sm.get_opcodes():
        if op == "equal":
            continue
        if op in ("replace", "delete"):
            for k in range(i1, i2):
                if outside[k]:
                    changed += 1
                    changed_tokens.append(orig_toks[k].text)
        elif op == "insert":
            # Insertion sits between original tokens i1-1 and i1.
            left_outside = i1 > 0 and outside[i1 - 1]
            right_outside = i1 < len(orig_toks) and outside[i1]
            # At a document edge, only one adjacent token exists.
            left_ok = (i1 == 0 and right_outside) or left_outside
            right_ok = (i1 == len(orig_toks) and left_outside) or right_outside
            if left_ok and right_ok:
                changed += 1  # Count the whole insertion once.
            else:
                forgiven += 1

    return UCRResult(
        ucr=min(changed / n_outside, 1.0),
        n_outside=n_outside,
        n_changed_outside=changed,
        n_boundary_insertions_forgiven=forgiven,
        changed_outside_tokens=changed_tokens,
    )


def find_span(document: str, needle: str) -> tuple[int, int]:
    """Return the character range of a unique match. Reject missing or repeated text."""
    first = document.find(needle)
    if first == -1:
        raise ValueError(f"needle not found: {needle!r}")
    if document.find(needle, first + 1) != -1:
        raise ValueError(f"needle is ambiguous (occurs 2+ times): {needle!r}")
    return (first, first + len(needle))
