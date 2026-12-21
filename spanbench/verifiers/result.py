"""The verdict object every verifier returns."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class VerifyResult:
    ok: bool
    # Repair prompts include these failure messages.
    reasons: list[str] = field(default_factory=list)
    # Include the change rate for renames or diagnostics for program failures.
    details: dict = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.ok

    @property
    def feedback(self) -> str:
        return "\n".join(f"- {r}" for r in self.reasons)
