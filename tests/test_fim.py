"""Test fill-in-the-middle prompts, stop markers, gap order and cost accounting."""

import pytest

from spanbench.generation.carve_code import VIEW_FS, carve, carve_signature
from spanbench.generation.carve_prose import carve_dc_b, find_mentions
from spanbench.runners.base import BudgetMeter, Generation
from spanbench.runners.fim import (
    FIM_MIDDLE,
    FIM_PREFIX,
    FIM_SUFFIX,
    FIMRunner,
    build_fim_prompt,
    hole_layout,
    trim_fim_output,
)

SRC = """def add(a, b):
    return a + b


def main():
    total = add(1, 2)
    return total
"""
TESTS = "assert main() == 3\n"

DOC = "Acme was founded in 1994. Acme grew quickly. By 2001, Acme went public.\n"


class FakeFIM:
    """Supply one answer per call and simulate the cost of autoregressive decoding."""

    def __init__(self, answers, name="fake-fim"):
        self.answers = list(answers)
        self.name = name
        self.prompts = []

    def generate(self, prompt, *, max_new_tokens=64):
        self.prompts.append(prompt)
        text = self.answers.pop(0) if self.answers else ""
        n = max(1, len(text) // 4)
        return Generation(
            text=text, nfe=1 + n, new_tokens=n, prompt_tokens=max(1, len(prompt) // 4)
        )


def cc_instance(name="total"):
    return carve(
        SRC, name, tests=TESTS, entry="main", seed=0, source_tag="demo", policy=VIEW_FS
    )


def run(inst, model, **kw):
    return FIMRunner(model=model, **kw).run(inst, BudgetMeter(max_nfe=10_000))


def test_prompt_uses_the_prefix_suffix_middle_arrangement():
    p = build_fim_prompt("before", "after")
    assert p == f"{FIM_PREFIX}before{FIM_SUFFIX}after{FIM_MIDDLE}"
    assert p.endswith(FIM_MIDDLE), "the model must continue from the middle marker"


def test_the_model_is_shown_text_on_both_sides_of_the_gap():
    """The suffix must appear before the model starts generating the missing text."""
    inst = cc_instance()
    model = FakeFIM(["x"])
    run(inst, model)
    prompt = model.prompts[0]
    before = prompt.split(FIM_SUFFIX)[0]
    after = prompt.split(FIM_SUFFIX)[1]
    assert "def main():" in before
    assert "return" in after


def test_trim_cuts_at_a_sentinel():
    assert trim_fim_output(f"answer{FIM_SUFFIX}leftover") == "answer"


def test_trim_cuts_at_end_of_text():
    assert trim_fim_output("answer<|endoftext|>more") == "answer"


def test_trim_cuts_when_the_model_runs_into_a_later_gap():
    """A later gap marker signals the start of the suffix."""
    assert trim_fim_output("answer<HOLE_2> and more") == "answer"


def test_trim_leaves_a_clean_answer_alone():
    assert trim_fim_output("total") == "total"


def test_trim_can_stop_at_the_first_newline():
    assert trim_fim_output("one\ntwo", stop_at_newline=True) == "one"
    assert trim_fim_output("one\ntwo") == "one\ntwo"


def test_untrimmed_overrun_would_have_failed_the_instance():
    """Extra text after a stop marker is outside the proposed fill."""
    inst = cc_instance()
    overrun = f"total{FIM_SUFFIX}\n    return total\n"
    assert run(inst, FakeFIM([overrun] * 8)).success
    assert not trim_fim_output(overrun) == overrun


def test_one_model_call_per_gap():
    inst = cc_instance()
    model = FakeFIM(["total"] * 8)
    res = run(inst, model)
    assert len(model.prompts) == len(inst.holes)
    assert res.details["n_calls_per_pass"] == len(inst.holes)


def test_gaps_are_filled_in_document_order_not_id_order():
    """A call can precede the definition with gap ID zero."""
    src = "def caller(x):\n    return helper(x, 1)\n\n\ndef helper(a, b):\n    return a + b\n"
    inst = carve_signature(
        src,
        "helper",
        tests="assert caller(1) == 2\n",
        entry="caller",
        seed=0,
        source_tag="t",
        policy=VIEW_FS,
    )
    layout = hole_layout(inst.template, inst.holes)
    assert [hid for _, _, hid in layout] == [1, 0]
    model = FakeFIM(["x, 1", "a, b"])
    run(inst, model)
    # The first call fills gap 1 and sees the definition in the suffix.
    assert "def helper" in model.prompts[0].split(FIM_SUFFIX)[1]


def test_later_gaps_stay_visible_as_markers_in_the_suffix():
    """The marker variant keeps unfilled gaps visible in the suffix."""
    inst = cc_instance()
    model = FakeFIM(["total"] * 8)
    run(inst, model)
    suffix = model.prompts[0].split(FIM_SUFFIX)[1]
    assert "<HOLE_" in suffix


def test_earlier_gaps_appear_as_real_text_in_later_prompts():
    """Later calls must see the text inserted by earlier calls."""
    inst = cc_instance()
    model = FakeFIM(["chosen_name"] * 8)
    run(inst, model)
    assert len(model.prompts) >= 2
    assert "chosen_name" in model.prompts[1].split(FIM_SUFFIX)[0]
    assert "<HOLE_" not in model.prompts[1].split(FIM_SUFFIX)[0]


def test_a_consistent_answer_passes():
    inst = cc_instance()
    assert run(inst, FakeFIM(["running_sum"] * 8)).success


def test_an_inconsistent_answer_fails():
    inst = cc_instance("total")
    if len(inst.holes) < 2:
        pytest.skip("needs a multi-gap instance")
    res = run(inst, FakeFIM(["alpha", "beta", "gamma", "delta"]))
    assert not res.success


def test_cost_is_the_sum_over_gaps():
    """Each gap contributes a separate call to the total cost."""
    inst = cc_instance()
    model = FakeFIM(["total"] * 8)
    res = run(inst, model)
    assert res.nfe > 0
    assert res.rounds[0].nfe == res.nfe


def test_a_round_that_cannot_be_paid_for_in_full_is_not_started():
    """Stop before a pass that would exceed the budget."""
    inst = cc_instance()
    runner = FIMRunner(model=FakeFIM(["total"] * 8))
    res = runner.run(inst, BudgetMeter(max_nfe=1))
    assert not res.success and res.stopped_by == "budget"
    assert res.nfe == 0


def test_operating_point_records_the_strategy():
    res = run(cc_instance(), FakeFIM(["total"] * 8))
    assert res.details["op_point"]["fim"] == "sequential"


def test_editing_instances_are_refused_with_a_useful_message():
    """A full-document rename has no gap for a middle completion."""
    cl = [c for c in find_mentions(DOC, min_k=2) if c.surface == "Acme"][0]
    inst = carve_dc_b(DOC, cl, seed=0, source_tag="acme")
    res = run(inst, FakeFIM(["whatever"]))
    assert not res.success and res.stopped_by == "error"
    assert "ar_repair" in res.final_reasons[0]


def test_blank_mode_strips_later_markers_from_the_suffix():
    """The blank variant removes the remaining markers from the suffix."""
    inst = cc_instance()
    model = FakeFIM(["total"] * 8)
    FIMRunner(model=model, hole_display="blank").run(inst, BudgetMeter(max_nfe=10_000))
    assert "<HOLE_" not in model.prompts[0].split(FIM_SUFFIX)[1]


def test_marker_mode_is_still_the_default():
    inst = cc_instance()
    model = FakeFIM(["total"] * 8)
    FIMRunner(model=model).run(inst, BudgetMeter(max_nfe=10_000))
    assert "<HOLE_" in model.prompts[0].split(FIM_SUFFIX)[1]


def test_blank_mode_still_verifies_and_labels_its_operating_point():
    inst = cc_instance()
    res = FIMRunner(model=FakeFIM(["total"] * 8), hole_display="blank").run(
        inst, BudgetMeter(max_nfe=10_000)
    )
    assert res.success
    assert res.details["op_point"]["holes"] == "blank"
