"""Test selective remasking and one JSON request per gap."""

import json
import re
from dataclasses import dataclass, field

from spanbench.generation import carve_code as cc
from spanbench.generation.schema import Instance
from spanbench.runners import build_runner
from spanbench.runners.base import BudgetMeter, Generation
from spanbench.runners.dllm_revise import _majority_dissenters
from spanbench.runners.models import ScriptedModel

SRC = "def f(nums):\n    acc = 0\n    for n in nums:\n        acc = acc + n\n    return acc\n"
TESTS = "assert f([1, 2, 3]) == 6"
MASK = "<|m|>"


def cc_instance():
    return cc.carve(SRC, "acc", tests=TESTS, entry="f", seed=0, source_tag="acc")


@dataclass
class FakeInfiller:
    """Replace each contiguous run of masks with the next scripted answer."""

    scripts: list[list[str]]
    mask_token: str = MASK
    prompts: list[str] = field(default_factory=list)
    _i: int = 0

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)

    def generate(self, prompt: str, *, max_new_tokens: int = 256) -> Generation:
        self.prompts.append(prompt)
        fills = self.scripts[min(self._i, len(self.scripts) - 1)]
        self._i += 1
        out, i = prompt, 0
        for f in fills:
            out = re.sub(f"(?:{re.escape(self.mask_token)})+", f, out, count=1)
            i += 1
        return Generation(text=out, nfe=64, new_tokens=8, prompt_tokens=10)


def mask_runs(prompt: str) -> int:
    return len(re.findall(f"(?:{re.escape(MASK)})+", prompt))


def test_majority_dissenters_strict_majority_only():
    assert _majority_dissenters(["a", "a", "b"]) == {2}
    assert _majority_dissenters(["a", "b"]) == set()  # tie: no signal
    assert _majority_dissenters(["a", "a", "a"]) == set()


def test_revise_freezes_majority_and_remasks_dissenter():
    inst = cc_instance()
    k = len(inst.holes)
    assert k >= 2
    # round 1: last span disagrees; round 2: the single remasked span fixed
    model = FakeInfiller([["acc"] * (k - 1) + ["zzz"], ["acc"]])
    runner = build_runner("dllm_revise", model, max_rounds=4)
    result = runner.run(inst, BudgetMeter())
    assert result.success and result.first_success_round == 2
    assert not result.rounds[0].ok
    assert mask_runs(model.prompts[0]) == k
    assert mask_runs(model.prompts[1]) == 1, "majority spans must be frozen as literal text"
    assert "acc" in model.prompts[1], "frozen fill must appear in the canvas"


def test_revise_full_remask_when_signal_names_every_hole():
    inst = cc_instance()
    k = len(inst.holes)
    # all fills agree but are invalid identifiers -> verifier names holes
    model = FakeInfiller([["1x"] * k, ["acc"] * k])
    runner = build_runner("dllm_revise", model, max_rounds=4)
    result = runner.run(inst, BudgetMeter())
    assert result.success and result.first_success_round == 2
    assert mask_runs(model.prompts[1]) == k, (
        "agreeing-but-invalid fills carry no partial signal: full remask"
    )


def test_revise_gives_up_at_max_rounds():
    inst = cc_instance()
    k = len(inst.holes)
    model = FakeInfiller([["1x"] * k])  # never improves
    runner = build_runner("dllm_revise", model, max_rounds=3)
    result = runner.run(inst, BudgetMeter())
    assert not result.success and len(result.rounds) == 3
    assert result.details["op_point"]["revise"] == "verifier-freeze"


DOC = (
    "Alan Shepard was an American astronaut. He was the first American "
    "in space. American history remembers him."
)


def loc_instance():
    spans, start = [], 0
    while (i := DOC.find("American", start)) >= 0:
        spans.append([i, i + len("American")])
        start = i + 1
    return Instance(
        task="dc_b",
        id="loc-rev-0",
        template=DOC,
        holes=[],
        constraints=[],
        verify={
            "kind": "locality",
            "original_surface": "American",
            "rename_to": "Solace",
            "ucr_max": 1.0,
        },
        meta={"instruction": "Replace every mention of 'American' with 'Solace'."},
        target_spans=spans,
    )


def test_revise_remasks_only_stale_spans_on_dcb():
    # round 1 leaves the middle mention stale; round 2 fixes only it
    model = FakeInfiller([["Solace", "American", "Solace"], ["Solace"]])
    runner = build_runner("dllm_revise", model, max_rounds=4)
    runner.window = "targets"
    result = runner.run(loc_instance(), BudgetMeter())
    assert result.success and result.first_success_round == 2
    assert mask_runs(model.prompts[0]) == 3
    assert mask_runs(model.prompts[1]) == 1


def test_ar_seq_commits_one_hole_per_call_in_document_order():
    inst = cc_instance()
    k = len(inst.holes)
    model = ScriptedModel([json.dumps({str(i): "acc"}) for i in range(k)])
    runner = build_runner("ar_seq", model, max_rounds=1)
    result = runner.run(inst, BudgetMeter())
    assert result.success and len(result.rounds) == k
    assert result.details["protocol"] == "sequential-json"


def test_ar_seq_later_prompts_contain_earlier_commitments():
    inst = cc_instance()
    k = len(inst.holes)
    seen = []
    real_gen = ScriptedModel.generate

    class Spy(ScriptedModel):
        def generate(self, prompt, *, max_new_tokens=256):
            seen.append(prompt)
            return real_gen(self, prompt, max_new_tokens=max_new_tokens)

    model = Spy([json.dumps({str(i): "acc"}) for i in range(k)])
    build_runner("ar_seq", model).run(inst, BudgetMeter())
    assert "<HOLE_" in seen[0]
    assert "acc" in seen[-1], "last prompt must show earlier fills as text"


def test_ar_seq_parse_miss_commits_empty_and_continues():
    inst = cc_instance()
    k = len(inst.holes)
    model = ScriptedModel(["no json here"] + [json.dumps({str(i): "acc"}) for i in range(1, k)])
    result = build_runner("ar_seq", model).run(inst, BudgetMeter())
    assert not result.success and len(result.rounds) == k
    assert not result.rounds[0].parse_ok


def test_ar_seq_refuses_locality():
    result = build_runner("ar_seq", ScriptedModel(["{}"])).run(loc_instance(), BudgetMeter())
    assert not result.success and result.stopped_by == "refusal"
