"""Fill masked spans or edit a region around each requested rename.

Infilling uses the mask counts stored with the task. A rename supplies the
original document and instruction, then masks either the targets, nearby
sentences or the entire document. Only target masking fixes all surrounding
text by construction.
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

Span = tuple[int, int]

MODE_INFILL = "infill"
MODE_WINDOW = "window"

# s1 and s3 include one or three neighboring sentences on each side.
WINDOW_SIZES = ("targets", "s1", "s3", "full")

# Split at punctuation or newlines when expanding an edit window.
_SENT_END = re.compile(r"(?<=[.!?])['\")\]]?\s+|\n+")

# Approximate tokens by character count only if tokenization fails.
_CHARS_PER_TOKEN = 3.5


def _est_tokens(text: str) -> int:
    return max(1, round(len(text) / _CHARS_PER_TOKEN))


def count_tokens(model, text: str) -> int:
    """Use the adapter or its tokenizer if available, then fall back to an estimate."""
    fn = getattr(model, "count_tokens", None)
    if callable(fn):
        try:
            return max(1, int(fn(text)))
        except Exception:
            pass
    tok = getattr(model, "_tok", None)
    if tok is not None:
        try:
            return max(1, len(tok(text, add_special_tokens=False).input_ids))
        except Exception:
            pass
    return _est_tokens(text)


def sentence_spans(text: str) -> list[Span]:
    """Char spans of the sentences in `text`, covering it completely."""
    out: list[Span] = []
    start = 0
    for m in _SENT_END.finditer(text):
        end = m.end()
        if end > start:
            out.append((start, end))
            start = end
    if start < len(text):
        out.append((start, len(text)))
    return out or [(0, len(text))]


def merge_spans(spans: list[Span]) -> list[Span]:
    """Sort and coalesce overlapping/adjacent spans."""
    if not spans:
        return []
    ordered = sorted(spans)
    out = [list(ordered[0])]
    for s, e in ordered[1:]:
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def editable_windows(document: str, targets: list[Span], size: str) -> list[Span]:
    """The spans the model is allowed to rewrite, for one window size."""
    if size == "targets":
        return merge_spans([tuple(t) for t in targets])
    if size == "full":
        return [(0, len(document))]
    if size not in ("s1", "s3"):
        raise ValueError(f"unknown window size {size!r}; expected {WINDOW_SIZES}")
    pad = 1 if size == "s1" else 3

    sents = sentence_spans(document)
    windows: list[Span] = []
    for ts, te in targets:
        # Every sentence the target touches, then `pad` sentences either side.
        idx = [i for i, (s, e) in enumerate(sents) if s < te and ts < e]
        if not idx:
            windows.append((ts, te))
            continue
        lo = max(0, min(idx) - pad)
        hi = min(len(sents) - 1, max(idx) + pad)
        windows.append((sents[lo][0], sents[hi][1]))
    return merge_spans(windows)


def _rename(text: str, old: str, new: str) -> str:
    """Apply a whole-word rename, matching the verifier's notion of a mention."""
    return re.sub(rf"(?<!\w){re.escape(old)}(?!\w)", new, text)


def marker_layout(template: str, holes: list[dict]) -> list[tuple[int, int, int]]:
    """Return marker positions and IDs in document order. A call can precede its definition."""
    out = []
    for h in holes:
        m = marker(int(h["id"]))
        i = template.find(m)
        if i < 0:
            raise ValueError(f"marker {m} missing from template")
        out.append((i, i + len(m), int(h["id"])))
    out.sort()
    return out


def build_canvas(reference: str, spans: list[Span], slots: list[int], mask_token: str) -> str:
    """Replace each span with `slots[i]` mask tokens, right to left."""
    if len(spans) != len(slots):
        raise ValueError("spans and slots must be the same length")
    out = reference
    for (s, e), n in sorted(zip(spans, slots), key=lambda t: t[0][0], reverse=True):
        out = out[:s] + mask_token * int(n) + out[e:]
    return out


def recover_fills(
    reference: str, spans: list[Span], output: str
) -> tuple[list[str] | None, str | None]:
    """Recover fills by locating the unchanged text between spans in order.

    Return an error if the expected text cannot be matched.
    """
    ordered = sorted(spans)
    literals = []
    prev = 0
    for s, e in ordered:
        literals.append(reference[prev:s])
        prev = e
    tail = reference[prev:]

    fills: list[str] = []
    pos = 0
    for i, lit in enumerate(literals):
        if lit:
            at = output.find(lit, pos)
            if at < 0:
                return None, (
                    f"the text before span {i} was not returned verbatim; a "
                    f"fixed-canvas fill must leave every unmasked character "
                    f"unchanged (looking for {lit[:40]!r})"
                )
            pos = at + len(lit)
        # The next unchanged segment marks the end of this fill.
        nxt = literals[i + 1] if i + 1 < len(literals) else tail
        if nxt:
            end = output.find(nxt, pos)
            if end < 0:
                return None, (
                    f"the text after span {i} was not returned verbatim "
                    f"(looking for {nxt[:40]!r})"
                )
        else:
            end = len(output)
        fills.append(output[pos:end])
        pos = end
    return fills, None


def splice(reference: str, spans: list[Span], fills: list[str]) -> str:
    """Reference with each span replaced by its fill (right to left)."""
    out = reference
    for (s, e), f in sorted(zip(spans, fills), key=lambda t: t[0][0], reverse=True):
        out = out[:s] + f + out[e:]
    return out


@dataclass
class DllmNativeRunner:
    """Fill a fixed set of masks. The window setting applies only to renames."""

    model: Model
    window: str = "s1"
    max_rounds: int = 1
    verify_timeout: float = 10.0
    name: str = "dllm_native"
    # Fraction of extra mask positions above the expected length.
    window_slack: float = 0.0

    def __post_init__(self):
        if self.window not in WINDOW_SIZES:
            raise ValueError(f"unknown window {self.window!r}; expected one of {WINDOW_SIZES}")

    @staticmethod
    def mode_for(instance) -> str:
        return MODE_WINDOW if instance.verify.get("kind") == "locality" else MODE_INFILL

    def _mask_token(self) -> str:
        mt = getattr(self.model, "mask_token", None)
        if not mt:
            raise ValueError(
                f"model {getattr(self.model, 'name', '?')} exposes no "
                f"`mask_token`; a fixed-canvas runner cannot build a canvas "
                f"without one"
            )
        return mt

    def _plan(self, instance) -> tuple[str, list[Span], list[int], list[int] | None]:
        """(reference, spans, slots, hole_ids) for this instance."""
        if self.mode_for(instance) == MODE_INFILL:
            layout = marker_layout(instance.template, instance.holes)
            by_id = {int(h["id"]): int(h["canvas_tokens"]) for h in instance.holes}
            spans = [(s, e) for s, e, _ in layout]
            ids = [hid for _, _, hid in layout]
            return instance.template, spans, [by_id[i] for i in ids], ids

        targets = [tuple(t) for t in (instance.target_spans or [])]
        if not targets:
            raise ValueError(f"{instance.id}: editing instance has no target_spans")
        windows = editable_windows(instance.template, targets, self.window)

        # Both names are supplied. Count tokens after applying the reference rename.
        # This gives the sampler the expected replacement length.
        old_s = (instance.verify or {}).get("original_surface")
        new_s = (instance.verify or {}).get("rename_to")
        slots = []
        for s, e in windows:
            text = instance.template[s:e]
            expected = _rename(text, old_s, new_s) if (old_s and new_s) else text
            n = count_tokens(self.model, expected)
            slots.append(max(1, int(round(n * (1.0 + self.window_slack)))))
        return instance.template, windows, slots, None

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
            prompt = header + build_canvas(reference, spans, slots, mask_token)
        except ValueError as e:
            result.stopped_by = "error"
            result.final_reasons = [f"{type(e).__name__}: {e}"]
            result.wall_time_s = time.perf_counter() - t_start
            result.details["op_point"] = self._op_point(instance, [])
            return result

        for rnd in range(1, self.max_rounds + 1):
            if not meter.can_afford(1):
                result.stopped_by = "budget"
                result.final_reasons = [
                    f"NFE budget ({meter.max_nfe}) exhausted before round {rnd}"
                ]
                break

            t_round = time.perf_counter()
            nfe_before = meter.nfe
            try:
                gen = self.model.generate(prompt, max_new_tokens=sum(slots))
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

            # Skip the prompt copy of the original document before matching fills.
            out_text = gen.text
            if header:
                at = out_text.find(header)
                if at != -1:
                    out_text = out_text[at + len(header) :]
            fills, err = recover_fills(reference, spans, out_text)
            if fills is None:
                ok, reasons, parse_ok = False, [err], False
            else:
                parse_ok = True
                if mode == MODE_INFILL:
                    response = {str(hid): f for hid, f in zip(hole_ids, fills)}
                else:
                    # Score the full reconstructed document, including text outside the
                    # windows.
                    response = splice(reference, spans, fills)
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

        result.nfe = meter.nfe
        result.wall_time_s = time.perf_counter() - t_start
        result.details["meter"] = meter.snapshot()
        result.details["op_point"] = self._op_point(instance, slots)
        result.details["mode"] = mode
        # Record the number of masks for each instance.
        result.details["canvas"] = {
            "n_spans": len(spans),
            "canvas_tokens": sum(slots),
            "editable_chars": sum(e - s for s, e in spans),
            "document_chars": len(reference),
        }
        return result

    def _window_header(self, instance, reference: str) -> str:
        """Show the instruction and the original document before the masked copy."""
        if self.mode_for(instance) != MODE_WINDOW:
            return ""
        instruction = (instance.meta or {}).get("instruction") or ""
        parts = [
            p
            for p in (
                instruction,
                "--- ORIGINAL DOCUMENT ---",
                reference,
                "--- REWRITTEN DOCUMENT (fill every masked region) ---",
            )
            if p
        ]
        return "\n\n".join(parts) + "\n"

    def _op_point(self, instance, slots: list[int]) -> dict:
        """Group results by the requested settings, excluding the mask count for each
        instance.
        """
        op: dict = {}
        is_window = self.mode_for(instance) == MODE_WINDOW
        if is_window:
            op["window"] = self.window
        steps = getattr(self.model, "steps", None)
        if steps is not None:
            op["steps"] = int(steps)
        if self.max_rounds != 1:
            op["R"] = self.max_rounds
        # Flag target-only edits so the report can distinguish guaranteed preservation.
        if is_window and self.window == "targets":
            op["interface_constrained"] = True
        return op
