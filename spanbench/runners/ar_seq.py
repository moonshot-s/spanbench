"""Request one JSON fill at a time, inserting each answer before the next call.

The prompt shows the remaining gaps. The verifier scores the completed
program after all calls.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from spanbench.generation.schema import marker, substitute
from spanbench.runners.ar_repair import (
    _describe_constraints,
    _first_json_object,
    _strip_fence,
)
from spanbench.runners.base import (
    BudgetExhausted,
    BudgetMeter,
    Model,
    RoundLog,
    RunResult,
)
from spanbench.runners.dllm_native import marker_layout
from spanbench.verifiers import verify

_RAW_KEEP = 800


def build_seq_prompt(instance, partial: str, hid: int) -> str:
    """Request only the current gap from the numbered template."""
    canvas = ", ".join(
        f"{marker(h['id'])} ({h['canvas_tokens']} token"
        f"{'s' if h['canvas_tokens'] != 1 else ''})"
        for h in instance.holes
    )
    kind = "program" if instance.verify.get("kind") == "code" else "document"
    tail = (
        "The program must pass its tests once every hole is filled.\n"
        if instance.verify.get("kind") == "code"
        else ""
    )
    return (
        f"Fill the holes in the {kind} below ONE AT A TIME, in document "
        f"order. Earlier holes are already filled in the text shown.\n\n"
        f"Holes: {canvas}\n\n"
        f"Constraints:\n{_describe_constraints(instance)}\n\n"
        f"{tail}"
        f"--- {kind.upper()} ---\n{partial}\n--- END {kind.upper()} ---\n\n"
        f"Now fill ONLY hole {hid}. Respond with ONLY a JSON object, "
        f'e.g. {{"{hid}": "value"}}.'
    )


@dataclass
class ARSeqRunner:
    """Fill gaps in document order with one call per gap and no repair."""

    model: Model
    max_rounds: int = 1  # Accepted for compatibility with the other runners.
    max_new_tokens: int = 128
    verify_timeout: float = 10.0
    name: str = "ar_seq"

    def run(self, instance, meter: BudgetMeter) -> RunResult:
        result = RunResult(
            instance_id=instance.id,
            runner=self.name,
            model=getattr(self.model, "name", type(self.model).__name__),
            success=False,
            nfe=0,
            wall_time_s=0.0,
            stopped_by="rounds",
        )
        t_start = time.perf_counter()

        if instance.verify.get("kind") == "locality" or not instance.holes:
            # A full-document rename has no infilling markers.
            result.stopped_by = "refusal"
            result.final_reasons = [
                "sequential per-hole commitment is undefined for whole-document edits"
            ]
            result.wall_time_s = time.perf_counter() - t_start
            result.details["op_point"] = {"R": 1}
            return result

        order = [hid for _, _, hid in marker_layout(instance.template, instance.holes)]
        fills: dict[int, str] = {}

        for step, hid in enumerate(order, start=1):
            if not meter.can_afford(1):
                result.stopped_by = "budget"
                result.final_reasons = [
                    f"NFE budget ({meter.max_nfe}) exhausted before hole {hid}"
                ]
                break
            partial = substitute(instance.template, fills)
            prompt = build_seq_prompt(instance, partial, hid)

            t_round = time.perf_counter()
            nfe_before = meter.nfe
            try:
                gen = self.model.generate(prompt, max_new_tokens=self.max_new_tokens)
                meter.charge(
                    gen.nfe, new_tokens=gen.new_tokens, prompt_tokens=gen.prompt_tokens
                )
            except BudgetExhausted as e:
                result.stopped_by = "budget"
                result.final_reasons = [str(e)]
                break
            except Exception as e:
                result.stopped_by = "error"
                result.final_reasons = [f"{type(e).__name__}: {e}"]
                break

            obj = _first_json_object(_strip_fence(gen.text))
            parse_ok = obj is not None
            if parse_ok:
                val = obj.get(str(hid))
                if val is None and obj:
                    val = next(iter(obj.values()))
                fills[hid] = "" if val is None else str(val)
            else:
                # Use an empty fill after a parse failure and continue with the remaining
                # gaps.
                fills[hid] = ""

            result.rounds.append(
                RoundLog(
                    round=step,
                    ok=parse_ok,
                    parse_ok=parse_ok,
                    nfe=meter.nfe - nfe_before,
                    nfe_cumulative=meter.nfe,
                    wall_s=time.perf_counter() - t_round,
                    reasons=[] if parse_ok else ["no JSON object in response"],
                    raw=gen.text[:_RAW_KEEP],
                )
            )

        response = {str(h): f for h, f in fills.items()}
        res = verify(instance, response, timeout=self.verify_timeout)
        result.success = res.ok
        if res.ok:
            result.first_success_round = 1
            result.stopped_by = "verified"
        else:
            result.final_reasons = list(res.reasons)[:6]
        result.details["verify"] = {
            k: v for k, v in res.details.items() if k != "filled_source"
        }

        result.nfe = meter.nfe
        result.wall_time_s = time.perf_counter() - t_start
        result.details["meter"] = meter.snapshot()
        result.details["op_point"] = {"R": 1}
        result.details["protocol"] = "sequential-json"
        return result
