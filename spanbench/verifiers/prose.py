"""Check rename counts and the allowed unintended change rate.

The original rule requires the old name to disappear and the replacement
to appear at least as often as the number of targets. A duplicate can hide
a missed target. Use the exact checker for a position-by-position comparison.
"""

from __future__ import annotations

from spanbench.verifiers.locality import count_surface, ucr
from spanbench.verifiers.result import VerifyResult

# Use the same word boundaries when constructing and checking a rename.
_word_count = count_surface


def verify_locality(instance, edited: str) -> VerifyResult:
    original = instance.template
    spans = [tuple(s) for s in (instance.target_spans or [])]
    old = instance.verify["original_surface"]
    new = instance.verify["rename_to"]
    ucr_max = float(instance.verify.get("ucr_max", 0.0))

    reasons: list[str] = []

    n_expected = len(spans)
    n_new = _word_count(edited, new)
    n_stale = _word_count(edited, old)

    if n_stale:
        reasons.append(
            f"{n_stale} mention(s) of {old!r} still remain; all {n_expected} "
            f"must become {new!r}"
        )
    if n_new < n_expected:
        reasons.append(
            f"found only {n_new} occurrence(s) of {new!r} but the document has "
            f"{n_expected} mention(s) to rename"
        )

    r = ucr(original, edited, spans)
    if r.ucr > ucr_max:
        sample = ", ".join(repr(t) for t in r.changed_outside_tokens[:8])
        reasons.append(
            f"UCR={r.ucr:.3f} exceeds the budget {ucr_max:.3f}: "
            f"{r.n_changed_outside} of {r.n_outside} tokens outside the "
            f"licensed spans changed (e.g. {sample}). Leave every other part "
            f"of the document byte-for-byte identical."
        )

    details = {
        "ucr": r.ucr,
        "n_outside": r.n_outside,
        "n_changed_outside": r.n_changed_outside,
        "n_boundary_insertions_forgiven": r.n_boundary_insertions_forgiven,
        "changed_outside_tokens": r.changed_outside_tokens[:32],
        "n_new_surface": n_new,
        "n_stale_surface": n_stale,
        "n_expected": n_expected,
    }
    return VerifyResult(not reasons, reasons, details)
