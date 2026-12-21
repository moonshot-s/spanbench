"""Define the runner interface and track calls, tokens and forward passes.

NFE counts model forward passes. The cost per pass can vary with input
length and model, so the meter also records elapsed time.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


class BudgetExhausted(RuntimeError):
    """Raised when a charge would exceed the instance's NFE cap."""

    def __init__(self, spent: int, cap: int, requested: int):
        super().__init__(
            f"NFE budget exhausted: {spent}/{cap} spent, {requested} more requested"
        )
        self.spent, self.cap, self.requested = spent, cap, requested


@dataclass
class BudgetMeter:
    """Track forward passes even when max_nfe is None and no limit applies."""

    max_nfe: int | None = None
    nfe: int = 0
    calls: int = 0
    new_tokens: int = 0
    prompt_tokens: int = 0
    _t0: float = field(default_factory=time.perf_counter, repr=False)

    def can_afford(self, n: int = 1) -> bool:
        return self.max_nfe is None or self.nfe + n <= self.max_nfe

    @property
    def remaining(self) -> float:
        return float("inf") if self.max_nfe is None else max(0, self.max_nfe - self.nfe)

    def charge(self, nfe: int, *, new_tokens: int = 0, prompt_tokens: int = 0) -> None:
        if nfe < 0:
            raise ValueError("nfe charge must be non-negative")
        if not self.can_afford(nfe):
            raise BudgetExhausted(self.nfe, self.max_nfe, nfe)
        self.nfe += nfe
        self.calls += 1
        self.new_tokens += new_tokens
        self.prompt_tokens += prompt_tokens

    @property
    def wall_time_s(self) -> float:
        return time.perf_counter() - self._t0

    def snapshot(self) -> dict:
        return {
            "nfe": self.nfe,
            "calls": self.calls,
            "new_tokens": self.new_tokens,
            "prompt_tokens": self.prompt_tokens,
            "max_nfe": self.max_nfe,
            "wall_time_s": round(self.wall_time_s, 4),
        }


@dataclass
class Generation:
    """An adapter response and the number of forward passes it used."""

    text: str
    nfe: int
    new_tokens: int = 0
    prompt_tokens: int = 0
    meta: dict = field(default_factory=dict)


@runtime_checkable
class Model(Protocol):
    """Minimal generation interface every adapter implements."""

    name: str

    def generate(self, prompt: str, *, max_new_tokens: int = 256) -> Generation: ...


@dataclass
class RoundLog:
    """One attempt to generate or correct an answer."""

    round: int
    ok: bool
    parse_ok: bool
    nfe: int  # Forward passes used in this round.
    nfe_cumulative: int
    wall_s: float
    reasons: list[str] = field(default_factory=list)
    raw: str = ""  # truncated model text, for failure analysis

    def as_dict(self) -> dict:
        return {
            "round": self.round,
            "ok": self.ok,
            "parse_ok": self.parse_ok,
            "nfe": self.nfe,
            "nfe_cumulative": self.nfe_cumulative,
            "wall_s": round(self.wall_s, 4),
            "reasons": self.reasons,
            "raw": self.raw,
        }


@dataclass
class RunResult:
    instance_id: str
    runner: str
    model: str
    success: bool
    nfe: int
    wall_time_s: float
    rounds: list[RoundLog] = field(default_factory=list)
    # First successful round, numbered from one. None means all attempts failed.
    first_success_round: int | None = None
    final_reasons: list[str] = field(default_factory=list)
    stopped_by: str = "verified"  # verified | rounds | budget | error
    details: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "instance_id": self.instance_id,
            "runner": self.runner,
            "model": self.model,
            "success": self.success,
            "nfe": self.nfe,
            "wall_time_s": round(self.wall_time_s, 4),
            "n_rounds": len(self.rounds),
            "first_success_round": self.first_success_round,
            "stopped_by": self.stopped_by,
            "final_reasons": self.final_reasons,
            "rounds": [r.as_dict() for r in self.rounds],
            "details": self.details,
        }


@runtime_checkable
class Runner(Protocol):
    name: str

    def run(self, instance, meter: BudgetMeter) -> RunResult: ...
