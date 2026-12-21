"""Retry selected spans after a failed diffusion answer.

Keep other fills as visible text. A named error or a disagreement with a
strict majority identifies spans to retry. Without a location, retry all spans.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass

from spanbench.runners.base import BudgetExhausted, BudgetMeter, RoundLog, RunResult
from spanbench.runners.dllm_native import (
    MODE_INFILL,
    MODE_WINDOW,
    DllmNativeRunner,
    build_canvas,
    recover_fills,
    splice,
)
from spanbench.verifiers import verify

# "hole 3:" at the start of a verifier reason names the offending hole.
_HOLE_RE = re.compile(r"^hole (\d+):")


def _majority_dissenters(fills: list[str]) -> set[int]:
    """Return indices outside the strict majority, or an empty set if there is no majority."""
    counts = Counter(f.strip() for f in fills)
    top, n_top = counts.most_common(1)[0]
    if n_top <= len(fills) - n_top:
        return set()
    return {i for i, f in enumerate(fills) if f.strip() != top}


@dataclass
class DllmReviseRunner(DllmNativeRunner):
    """Retry masked spans using the verifier's feedback."""

    max_rounds: int = 4
    name: str = "dllm_revise"

    def _remask(
        self,
        instance,
        mode: str,
        fills: list[str],
        hole_ids: list[int] | None,
        reasons: list[str],
    ) -> set[int]:
        """Choose spans to mask again after a failed check."""
        remask: set[int] = set()
        if mode == MODE_WINDOW:
            old = (instance.verify or {}).get("original_surface")
            if old:
                remask = {i for i, f in enumerate(fills) if old in f}
        else:
            # Use majority agreement only for tasks that require identical fills.
            has_equal = any(c.get("type") == "equal" for c in (instance.constraints or []))
            if has_equal:
                remask = _majority_dissenters(fills)
            named: set[int] = set()
            for r in reasons:
                m = _HOLE_RE.match(r)
                if m:
                    named.add(int(m.group(1)))
            if named and hole_ids:
                remask |= {i for i, hid in enumerate(hole_ids) if hid in named}
        # Retry all spans if the error cannot be localized.
        return remask or set(range(len(fills)))

    def run(self, instance, meter: BudgetMeter) -> RunResult:
        mode = self.mode_for(instance)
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
        try:
            reference, spans, slots, hole_ids = self._plan(instance)
            mask_token = self._mask_token()
            header = self._window_header(instance, reference)
        except ValueError as e:
            result.stopped_by = "error"
            result.final_reasons = [f"{type(e).__name__}: {e}"]
            result.wall_time_s = time.perf_counter() - t_start
            result.details["op_point"] = self._op_point(instance, [])
            return result

        order = sorted(range(len(spans)), key=lambda i: spans[i][0])
        fills: list[str | None] = [None] * len(spans)

        for rnd in range(1, self.max_rounds + 1):
            if not meter.can_afford(1):
                result.stopped_by = "budget"
                result.final_reasons = [
                    f"NFE budget ({meter.max_nfe}) exhausted before round {rnd}"
                ]
                break

            # Insert the fixed fills and recompute offsets for the remaining masks.
            active = [i for i in order if fills[i] is None]
            parts, spans_r, prev = [], [], 0
            for i in order:
                s, e = spans[i]
                parts.append(reference[prev:s])
                cur = sum(len(p) for p in parts)
                if fills[i] is None:
                    spans_r.append((cur, cur + (e - s)))
                    parts.append(reference[s:e])
                else:
                    parts.append(fills[i])
                prev = e
            parts.append(reference[prev:])
            reference_r = "".join(parts)
            slots_r = [slots[i] for i in active]
            prompt = header + build_canvas(reference_r, spans_r, slots_r, mask_token)

            t_round = time.perf_counter()
            nfe_before = meter.nfe
            try:
                gen = self.model.generate(prompt, max_new_tokens=sum(slots_r))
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

            out_text = gen.text
            if header:
                at = out_text.find(header)
                if at != -1:
                    out_text = out_text[at + len(header) :]
            new_fills, err = recover_fills(reference_r, spans_r, out_text)
            if new_fills is None:
                ok, reasons, parse_ok = False, [err], False
            else:
                parse_ok = True
                for i, f in zip(active, new_fills):
                    fills[i] = f
                merged = [f if f is not None else "" for f in fills]
                if mode == MODE_INFILL:
                    response = {str(hole_ids[i]): merged[i] for i in range(len(merged))}
                else:
                    response = splice(reference, spans, merged)
                res = verify(instance, response, timeout=self.verify_timeout)
                ok, reasons = res.ok, list(res.reasons)
                result.details["verify"] = {
                    k: v for k, v in res.details.items() if k != "filled_source"
                }

            result.rounds.append(
                RoundLog(
                    round=rnd,
                    ok=ok,
                    parse_ok=parse_ok,
                    nfe=meter.nfe - nfe_before,
                    nfe_cumulative=meter.nfe,
                    wall_s=time.perf_counter() - t_round,
                    reasons=reasons[:6],
                    raw=gen.text[:800],
                )
            )
            if ok:
                result.success = True
                result.first_success_round = rnd
                result.stopped_by = "verified"
                break
            result.final_reasons = reasons[:6]

            if parse_ok:
                merged = [f if f is not None else "" for f in fills]
                for i in self._remask(instance, mode, merged, hole_ids, reasons):
                    fills[i] = None
            # If fill recovery fails, retry the same active spans.

        result.nfe = meter.nfe
        result.wall_time_s = time.perf_counter() - t_start
        result.details["meter"] = meter.snapshot()
        op = self._op_point(instance, slots)
        op["revise"] = "verifier-freeze"
        result.details["op_point"] = op
        result.details["mode"] = mode
        return result
