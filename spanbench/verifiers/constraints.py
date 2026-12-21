"""Check constraints on individual fills and groups of fills."""

from __future__ import annotations

import keyword
import re

from spanbench.verifiers.result import VerifyResult


def _normalize(response: dict) -> dict[int, str]:
    """Accept either integer IDs or their JSON string equivalents."""
    out: dict[int, str] = {}
    for k, v in response.items():
        try:
            out[int(k)] = v if isinstance(v, str) else str(v)
        except (TypeError, ValueError):
            raise ValueError(f"un-coercible hole id {k!r}")
    return out


def check_constraints(instance, response: dict) -> VerifyResult:
    try:
        fills = _normalize(response)
    except ValueError as e:
        return VerifyResult(False, [str(e)])

    reasons: list[str] = []
    hole_ids = [h["id"] for h in instance.holes]

    missing = [i for i in hole_ids if i not in fills]
    if missing:
        reasons.append(f"holes {missing} were not filled; every hole needs a fill")
    extra = [i for i in fills if i not in hole_ids]
    if extra:
        reasons.append(f"hole ids {extra} do not exist in this instance")
    empty = [i for i in hole_ids if i in fills and not fills[i].strip()]
    if empty:
        reasons.append(f"holes {empty} were filled with empty text")
    if reasons:
        return VerifyResult(False, reasons)

    for c in instance.constraints:
        ctype = c.get("type")
        ids = c.get("holes", hole_ids)

        if ctype == "equal":
            vals = {fills[i] for i in ids}
            if len(vals) > 1:
                by_hole = ", ".join(f"hole {i}={fills[i]!r}" for i in ids)
                reasons.append(
                    f"all {len(ids)} holes must receive the SAME text, but got "
                    f"{len(vals)} distinct values: {by_hole}"
                )

        elif ctype == "exact":
            want = c["value"]
            bad = [i for i in ids if fills[i] != want]
            if bad:
                reasons.append(
                    f"holes {bad} must be exactly {want!r} (the identifier is "
                    f"still visible elsewhere in the file)"
                )

        elif ctype == "python_identifier":
            for i in ids:
                v = fills[i]
                if not v.isidentifier():
                    reasons.append(f"hole {i}: {v!r} is not a valid Python identifier")
                elif keyword.iskeyword(v):
                    reasons.append(f"hole {i}: {v!r} is a reserved Python keyword")

        elif ctype == "regex":
            pat = re.compile(c["pattern"])
            for i in ids:
                if not pat.match(fills[i]):
                    reasons.append(
                        f"hole {i}: {fills[i]!r} does not match the required "
                        f"form {c['pattern']}"
                    )

        elif ctype in ("replace_all", "ucr_at_most"):
            # The prose verifier checks the full document.
            continue

        elif ctype == "structural_agreement":
            # The structural verifier parses the definition and its calls together.
            continue

        else:
            return VerifyResult(False, [f"unknown constraint type {ctype!r}"])

    return VerifyResult(not reasons, reasons, {"fills": {str(k): v for k, v in fills.items()}})
