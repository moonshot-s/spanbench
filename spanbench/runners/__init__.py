"""Map command-line runner names to their implementations."""

from __future__ import annotations

from spanbench.runners.base import (
    BudgetExhausted,
    BudgetMeter,
    Generation,
    Model,
    RoundLog,
    Runner,
    RunResult,
)
from spanbench.runners.ar_repair import ARRepairRunner
from spanbench.runners.ar_seq import ARSeqRunner
from spanbench.runners.fim import FIMRunner
from spanbench.runners.dllm_native import (
    WINDOW_SIZES,
    DllmNativeRunner,
)
from spanbench.runners.dllm_revise import DllmReviseRunner

REGISTRY = {
    "ar_repair": ARRepairRunner,
    # Use the same implementation for single attempts and retries.
    "ar_single": lambda model, **kw: ARRepairRunner(
        model=model, **{**kw, "max_rounds": 1, "name": "ar_single"}
    ),
    # The patch runner supplies replacements only at marked positions.
    "ar_patch": lambda model, **kw: ARRepairRunner(
        model=model, **{**kw, "patch_locality": True, "name": "ar_patch"}
    ),
    # Fill one gap per call in document order.
    "fim": FIMRunner,
    # The blank variant removes later markers from the suffix.
    "fim_blank": lambda model, **kw: FIMRunner(model=model, **{**kw, "hole_display": "blank"}),
    "ar_seq": ARSeqRunner,
    # Retry selected gaps using verifier feedback.
    "dllm_revise": DllmReviseRunner,
    "dllm_native": DllmNativeRunner,
    # Group window sizes under the same diffusion runner in reports.
    **{
        f"dllm_{w}": (
            lambda w: (
                lambda model, **kw: DllmNativeRunner(
                    model=model,
                    **{**kw, "window": w},
                )
            )
        )(w)
        for w in WINDOW_SIZES
    },
}


def build_runner(name: str, model, **kwargs):
    if name not in REGISTRY:
        raise KeyError(f"unknown runner {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name](model=model, **kwargs)


__all__ = [
    "REGISTRY",
    "build_runner",
    "ARRepairRunner",
    "DllmNativeRunner",
    "FIMRunner",
    "WINDOW_SIZES",
    "BudgetMeter",
    "BudgetExhausted",
    "Generation",
    "Model",
    "Runner",
    "RunResult",
    "RoundLog",
]
