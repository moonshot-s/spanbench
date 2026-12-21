"""Check infilling responses and full-document renames.

Infilling uses a mapping from gap IDs to text. Renames use a complete
document. Each check returns a verdict, reasons and any measured values.
"""

from __future__ import annotations

from spanbench.verifiers.result import VerifyResult
from spanbench.verifiers.constraints import check_constraints
from spanbench.verifiers.code import run_code_tests
from spanbench.verifiers.prose import verify_locality
from spanbench.verifiers.structural import check_structural_agreement

__all__ = [
    "VerifyResult",
    "verify",
    "check_constraints",
    "run_code_tests",
    "verify_locality",
    "check_structural_agreement",
]


def normalize_fills(response: dict) -> dict:
    """Strip surrounding whitespace once so every check uses the same fills."""
    return {k: (v.strip() if isinstance(v, str) else v) for k, v in response.items()}


def verify(instance, response, *, timeout: float = 10.0) -> VerifyResult:
    """Check a fill mapping or a full document against the task's rules."""
    kind = instance.verify.get("kind")

    if kind == "locality":
        if not isinstance(response, str):
            return VerifyResult(
                False, ["locality tasks expect the full edited document as a string"]
            )
        return verify_locality(instance, response)

    if not isinstance(response, dict):
        return VerifyResult(False, [f"{kind} tasks expect a mapping of hole id -> fill"])

    response = normalize_fills(response)

    # Check the supplied constraints before running any program.
    res = check_constraints(instance, response)
    if not res.ok:
        return res

    if kind == "code":
        return run_code_tests(instance, response, timeout=timeout)
    if kind == "code_structural":
        # Report signature errors directly before running the tests.
        res = check_structural_agreement(instance, response)
        if not res.ok:
            return res
        return run_code_tests(instance, response, timeout=timeout)
    if kind == "prose_consistency":
        return res
    return VerifyResult(False, [f"unknown verify kind {kind!r}"])
