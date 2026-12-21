"""Ask for a complete answer, check it and retry with feedback if allowed.

Infilling returns a JSON object keyed by gap number. A rename can use a
full document or one replacement per marked mention. The editor applies
those replacements at the supplied offsets.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

from spanbench.generation.schema import marker
from spanbench.runners.base import (
    BudgetExhausted,
    BudgetMeter,
    Model,
    RoundLog,
    RunResult,
)
from spanbench.verifiers import verify

# Maximum response length in characters for the log and repair prompt.
_RAW_KEEP = 800

_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_+-]*\n(.*?)\n?```\s*$", re.DOTALL)


def _describe_constraints(instance) -> str:
    lines = []
    for c in instance.constraints:
        t = c.get("type")
        if t == "equal":
            lines.append(
                f"* Holes {c['holes']} must all be filled with the SAME text. "
                f"Any valid choice is accepted as long as every hole agrees."
            )
        elif t == "exact":
            lines.append(f"* Holes {c['holes']} must be filled with exactly `{c['value']}`.")
        elif t == "python_identifier":
            lines.append(f"* Holes {c['holes']} must be valid, non-keyword Python identifiers.")
        elif t == "regex":
            lines.append(f"* Holes {c['holes']} must match the pattern `{c['pattern']}`.")
    return "\n".join(lines)


def build_patch_prompt(instance) -> str:
    """Request a JSON replacement for each marked mention."""
    spans = sorted(tuple(s) for s in (instance.target_spans or []))
    marked = instance.template
    for i in range(len(spans) - 1, -1, -1):
        a, b = spans[i]
        marked = marked[:a] + marker(i) + marked[b:]
    old = instance.verify["original_surface"]
    new = instance.verify["rename_to"]
    ids = [str(i) for i in range(len(spans))]
    return (
        f"The document below had every mention of {old!r} cut out and "
        f"replaced by a numbered hole marker. The edit being made replaces "
        f"every mention of {old!r} with {new!r}; everything outside the "
        f"holes is immutable and will be kept byte-for-byte.\n\n"
        f"--- DOCUMENT ---\n{marked}\n--- END DOCUMENT ---\n\n"
        f"Respond with ONLY a JSON object mapping each hole id to its "
        f'replacement text, e.g. {{"0": "value", "1": "value"}}. '
        f"Fill all of: {ids}."
    )


def splice_patch(instance, fills: dict) -> str:
    """Apply patches from right to left. A missing entry leaves the original text in place."""
    spans = sorted(tuple(s) for s in (instance.target_spans or []))
    doc = instance.template
    for i in range(len(spans) - 1, -1, -1):
        a, b = spans[i]
        fill = fills.get(str(i))
        if fill is not None:
            doc = doc[:a] + fill + doc[b:]
    return doc


def build_propose_prompt(instance, patch: bool = False) -> str:
    """First-attempt prompt."""
    if instance.verify.get("kind") == "locality":
        if patch:
            return build_patch_prompt(instance)
        return (
            f"{instance.meta['instruction']}\n\n"
            f"--- DOCUMENT ---\n{instance.template}\n--- END DOCUMENT ---\n\n"
            f"Return only the rewritten document, with no commentary and no "
            f"code fences."
        )

    hole_ids = [h["id"] for h in instance.holes]
    canvas = ", ".join(
        f"{marker(h['id'])} ({h['canvas_tokens']} token"
        f"{'s' if h['canvas_tokens'] != 1 else ''})"
        for h in instance.holes
    )
    kind = "program" if instance.verify.get("kind") == "code" else "document"
    tail = (
        "The program must pass its tests once the holes are filled.\n"
        if instance.verify.get("kind") == "code"
        else ""
    )
    return (
        f"Fill every hole in the {kind} below.\n\n"
        f"Holes: {canvas}\n\n"
        f"Constraints:\n{_describe_constraints(instance)}\n\n"
        f"{tail}"
        f"--- {kind.upper()} ---\n{instance.template}\n--- END {kind.upper()} ---\n\n"
        f"Respond with ONLY a JSON object mapping each hole id to its fill, "
        f'e.g. {{"0": "value", "1": "value"}}. Fill all of: {hole_ids}.'
    )


def build_revise_prompt(
    instance, previous: str, feedback: str, round_no: int, patch: bool = False
) -> str:
    """Include the last answer and the verifier's feedback in the next prompt."""
    base = build_propose_prompt(instance, patch=patch)
    return (
        f"{base}\n\n"
        f"--- ATTEMPT {round_no} (REJECTED) ---\n{previous[:_RAW_KEEP]}\n\n"
        f"The verifier rejected it for these reasons:\n{feedback}\n\n"
        f"Fix exactly those problems and return the corrected answer in the "
        f"same format. Do not change anything that was not criticised."
    )


def _strip_fence(text: str) -> str:
    m = _FENCE_RE.match(text)
    return m.group(1) if m else text


def _first_json_object(text: str) -> dict | None:
    """Extract the first balanced {...} that parses as a JSON object."""
    for start in (i for i, ch in enumerate(text) if ch == "{"):
        depth, in_str, esc = 0, False, False
        for j in range(start, len(text)):
            ch = text[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : j + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(obj, dict):
                        return obj
                    break
    return None


def parse_response(instance, text: str, patch: bool = False):
    """Return the parsed answer and any error. For a patch, reconstruct the full document."""
    if instance.verify.get("kind") == "locality":
        if patch:
            obj = _first_json_object(_strip_fence(text))
            if obj is None:
                return None, (
                    "no JSON object found in the response; reply with only a "
                    'JSON object like {"0": "value", "1": "value"}'
                )
            fills = {str(k): ("" if v is None else str(v)) for k, v in obj.items()}
            return splice_patch(instance, fills), None
        doc = _strip_fence(text).strip("\n")
        if not doc.strip():
            return None, "the response was empty; return the full rewritten document"
        return doc, None

    obj = _first_json_object(_strip_fence(text))
    if obj is None:
        return None, (
            "no JSON object found in the response; reply with only a JSON "
            'object like {"0": "value", "1": "value"}'
        )
    return {str(k): ("" if v is None else str(v)) for k, v in obj.items()}, None


@dataclass
class ARRepairRunner:
    """Stop at the first success or when the round or forward-pass limit is reached."""

    model: Model
    max_rounds: int = 4
    max_new_tokens: int = 384
    verify_timeout: float = 10.0
    name: str = "ar_repair"
    # Request patches for renames. Other tasks keep their usual format.
    patch_locality: bool = False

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
        prompt = build_propose_prompt(instance, patch=self.patch_locality)
        last_raw = ""

        for rnd in range(1, self.max_rounds + 1):
            # Avoid starting a generation that the remaining budget cannot cover.
            if not meter.can_afford(1):
                result.stopped_by = "budget"
                result.final_reasons = [
                    f"NFE budget ({meter.max_nfe}) exhausted before round {rnd}"
                ]
                break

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
            except Exception as e:  # Record adapter failures in the run log.
                result.stopped_by = "error"
                result.final_reasons = [f"{type(e).__name__}: {e}"]
                break

            last_raw = gen.text
            parsed, parse_err = parse_response(instance, gen.text, patch=self.patch_locality)
            if parsed is None:
                res_ok, reasons = False, [parse_err]
            else:
                res = verify(instance, parsed, timeout=self.verify_timeout)
                res_ok, reasons = res.ok, list(res.reasons)
                # Keep the verifier details for failed attempts as well as successes.
                result.details["verify"] = {
                    k: v for k, v in res.details.items() if k != "filled_source"
                }

            result.rounds.append(
                RoundLog(
                    round=rnd,
                    ok=res_ok,
                    parse_ok=parsed is not None,
                    nfe=meter.nfe - nfe_before,
                    nfe_cumulative=meter.nfe,
                    wall_s=time.perf_counter() - t_round,
                    reasons=reasons[:6],
                    raw=gen.text[:_RAW_KEEP],
                )
            )

            if res_ok:
                result.success = True
                result.first_success_round = rnd
                result.stopped_by = "verified"
                break

            feedback = "\n".join(f"- {r}" for r in reasons)
            result.final_reasons = reasons[:6]
            prompt = build_revise_prompt(
                instance, last_raw, feedback, rnd, patch=self.patch_locality
            )

        result.nfe = meter.nfe
        result.wall_time_s = time.perf_counter() - t_start
        result.details["meter"] = meter.snapshot()
        # Group results by the allowed number of rounds.
        result.details["op_point"] = {"R": self.max_rounds}
        # The editor can only change marked mentions in patch mode.
        if self.patch_locality and instance.verify.get("kind") == "locality":
            result.details["op_point"]["interface_constrained"] = True
        return result
