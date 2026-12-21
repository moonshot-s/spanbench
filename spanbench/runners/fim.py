"""Fill one gap at a time using prefix, suffix and middle markers.

Each call sees earlier fills in the prefix. Later gaps can appear as
markers or blanks in the suffix. Score the result after the last gap.
"""

from __future__ import annotations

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

# Default markers for Qwen2.5-Coder.
FIM_PREFIX = "<|fim_prefix|>"
FIM_SUFFIX = "<|fim_suffix|>"
FIM_MIDDLE = "<|fim_middle|>"
FIM_PAD = "<|fim_pad|>"

# Stop when the generated text reaches a delimiter.
_STOP_MARKERS = (
    FIM_PREFIX,
    FIM_SUFFIX,
    FIM_MIDDLE,
    FIM_PAD,
    "<|endoftext|>",
    "<|im_end|>",
    "<|file_sep|>",
    "<|repo_name|>",
)

_HOLE_RE = re.compile(r"<HOLE_\d+>")


def build_fim_prompt(
    prefix: str,
    suffix: str,
    *,
    fim_prefix: str = FIM_PREFIX,
    fim_suffix: str = FIM_SUFFIX,
    fim_middle: str = FIM_MIDDLE,
) -> str:
    """Place the suffix before the middle marker so the model sees both sides."""
    return f"{fim_prefix}{prefix}{fim_suffix}{suffix}{fim_middle}"


def trim_fim_output(text: str, *, stop_at_newline: bool = False) -> str:
    """Remove text after the first stop marker or later gap marker."""
    cut = len(text)
    for m in _STOP_MARKERS:
        i = text.find(m)
        if i != -1:
            cut = min(cut, i)
    # A later marker indicates that the model started repeating the suffix.
    hole = _HOLE_RE.search(text)
    if hole:
        cut = min(cut, hole.start())
    out = text[:cut]
    if stop_at_newline and "\n" in out:
        out = out.split("\n", 1)[0]
    return out


def hole_layout(template: str, holes: list[dict]) -> list[tuple[int, int, int]]:
    """List markers in document order, which may differ from their numeric order."""
    out = []
    for h in holes:
        m = marker(int(h["id"]))
        i = template.find(m)
        if i < 0:
            raise ValueError(f"marker {m} missing from template")
        out.append((i, i + len(m), int(h["id"])))
    out.sort()
    return out


@dataclass
class FIMRunner:
    """Run one call per gap. When retries are enabled, repeat the entire pass."""

    model: Model
    max_rounds: int = 1
    max_new_tokens: int = 64
    verify_timeout: float = 10.0
    stop_at_newline: bool = False
    # Control how later gaps appear in the suffix.
    # Keep their markers or remove them to leave blanks.
    hole_display: str = "marker"
    fim_prefix: str = FIM_PREFIX
    fim_suffix: str = FIM_SUFFIX
    fim_middle: str = FIM_MIDDLE
    name: str = "fim"

    def _fill_once(self, instance, meter: BudgetMeter, layout) -> tuple[dict, int, str]:
        """One pass over every gap. Returns (fills, nfe_spent, last_raw)."""
        fills: dict[str, str] = {}
        spent_before = meter.nfe
        last_raw = ""
        template = instance.template

        for pos, (start, end, hole_id) in enumerate(layout):
            # Include the actual earlier fills in the prefix.
            prefix = template[:start]
            for _s, _e, earlier in layout[:pos]:
                prefix = prefix.replace(marker(earlier), fills[str(earlier)])
            suffix = template[end:]
            if self.hole_display == "blank":
                for _s2, _e2, later in layout[pos + 1 :]:
                    suffix = suffix.replace(marker(later), "")

            prompt = build_fim_prompt(
                prefix,
                suffix,
                fim_prefix=self.fim_prefix,
                fim_suffix=self.fim_suffix,
                fim_middle=self.fim_middle,
            )
            gen = self.model.generate(prompt, max_new_tokens=self.max_new_tokens)
            meter.charge(gen.nfe, new_tokens=gen.new_tokens, prompt_tokens=gen.prompt_tokens)
            last_raw = gen.text
            fills[str(hole_id)] = trim_fim_output(
                gen.text, stop_at_newline=self.stop_at_newline
            ).strip()

        return fills, meter.nfe - spent_before, last_raw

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

        if instance.verify.get("kind") == "locality":
            # The full-document task has no gap for a middle completion.
            result.stopped_by = "error"
            result.final_reasons = [
                "FIM fills a gap between a prefix and a suffix, and an editing "
                "instance has no gap. Use --runner ar_repair for DC-b."
            ]
            result.wall_time_s = time.perf_counter() - t_start
            result.details["op_point"] = self._op_point()
            return result

        try:
            layout = hole_layout(instance.template, instance.holes)
        except ValueError as e:
            result.stopped_by = "error"
            result.final_reasons = [str(e)]
            result.wall_time_s = time.perf_counter() - t_start
            result.details["op_point"] = self._op_point()
            return result

        for rnd in range(1, self.max_rounds + 1):
            # Check the budget before starting a full pass.
            if not meter.can_afford(len(layout)):
                result.stopped_by = "budget"
                result.final_reasons = [
                    f"NFE budget ({meter.max_nfe}) cannot cover {len(layout)} "
                    f"FIM call(s) for round {rnd}"
                ]
                break

            t_round = time.perf_counter()
            nfe_before = meter.nfe
            try:
                fills, _spent, last_raw = self._fill_once(instance, meter, layout)
            except BudgetExhausted as e:
                result.stopped_by = "budget"
                result.final_reasons = [str(e)]
                break
            except Exception as e:
                result.stopped_by = "error"
                result.final_reasons = [f"{type(e).__name__}: {e}"]
                break

            res = verify(instance, fills, timeout=self.verify_timeout)
            result.details["verify"] = {
                k: v for k, v in res.details.items() if k != "filled_source"
            }
            result.rounds.append(
                RoundLog(
                    round=rnd,
                    ok=res.ok,
                    parse_ok=True,
                    nfe=meter.nfe - nfe_before,
                    nfe_cumulative=meter.nfe,
                    wall_s=time.perf_counter() - t_round,
                    reasons=list(res.reasons)[:6],
                    raw=last_raw[:800],
                )
            )
            if res.ok:
                result.success = True
                result.first_success_round = rnd
                result.stopped_by = "verified"
                break
            result.final_reasons = list(res.reasons)[:6]

        result.nfe = meter.nfe
        result.wall_time_s = time.perf_counter() - t_start
        result.details["meter"] = meter.snapshot()
        result.details["op_point"] = self._op_point()
        result.details["n_calls_per_pass"] = len(instance.holes)
        return result

    def _op_point(self) -> dict:
        op: dict = {"fim": "sequential"}
        if self.hole_display != "marker":
            op["holes"] = self.hole_display
        if self.max_rounds != 1:
            op["R"] = self.max_rounds
        return op
