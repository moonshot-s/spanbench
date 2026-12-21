"""Test mask placement, fill recovery and cost accounting with scripted responses."""

import pytest

from spanbench.generation.carve_code import VIEW_FS, carve, carve_signature
from spanbench.generation.carve_prose import carve_dc_b, find_mentions
from spanbench.generation.schema import marker
from spanbench.harness import gold_full_text
from spanbench.runners.base import BudgetMeter
from spanbench.runners.dllm_native import (
    MODE_INFILL,
    MODE_WINDOW,
    WINDOW_SIZES,
    DllmNativeRunner,
    build_canvas,
    editable_windows,
    marker_layout,
    merge_spans,
    recover_fills,
    sentence_spans,
    splice,
)
from spanbench.runners.models import ScriptedInfiller

SRC = """def add(a, b):
    return a + b


def main():
    total = add(1, 2)
    return total
"""
TESTS = "assert main() == 3\n"

DOC = (
    "Acme was founded in 1994. The company grew quickly.\n"
    "Later, Acme opened an office abroad. Analysts praised the move.\n"
    "By 2001, Acme employed two hundred people. It then went public.\n"
)


def cc_instance(name="total"):
    return carve(
        SRC, name, tests=TESTS, entry="main", seed=0, source_tag="demo", policy=VIEW_FS
    )


def dcb_instance():
    cl = [c for c in find_mentions(DOC, min_k=2) if c.surface == "Acme"][0]
    return carve_dc_b(DOC, cl, seed=0, source_tag="acme")


def run(inst, model, **kw):
    runner = DllmNativeRunner(model=model, **kw)
    return runner.run(inst, BudgetMeter(max_nfe=1000))


def test_sentence_spans_cover_the_text_exactly():
    spans = sentence_spans(DOC)
    assert spans[0][0] == 0 and spans[-1][1] == len(DOC)
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:])), "no gaps"


def test_sentence_spans_handles_text_without_terminators():
    assert sentence_spans("no punctuation here") == [(0, 19)]


def test_merge_spans_coalesces_overlaps_and_sorts():
    assert merge_spans([(10, 20), (0, 5), (15, 30)]) == [(0, 5), (10, 30)]


def test_merge_spans_of_nothing_is_empty():
    assert merge_spans([]) == []


@pytest.mark.parametrize("size", WINDOW_SIZES)
def test_windows_always_contain_every_target(size):
    inst = dcb_instance()
    targets = [tuple(t) for t in inst.target_spans]
    wins = editable_windows(inst.template, targets, size)
    for ts, te in targets:
        assert any(ws <= ts and te <= we for ws, we in wins), (
            f"target ({ts},{te}) not inside any {size} window"
        )


def test_window_sizes_are_monotonically_wider():
    """Wider edit windows must include the narrower ones."""
    inst = dcb_instance()
    targets = [tuple(t) for t in inst.target_spans]
    widths = [
        sum(e - s for s, e in editable_windows(inst.template, targets, w))
        for w in ("targets", "s1", "s3", "full")
    ]
    assert widths[0] < widths[1] <= widths[2] <= widths[3], widths
    assert widths[3] == len(inst.template), "full must be the whole document"


def test_unknown_window_size_is_refused():
    with pytest.raises(ValueError, match="unknown window size"):
        editable_windows(DOC, [(0, 4)], "s7")


def test_runner_refuses_an_unknown_window_at_construction():
    with pytest.raises(ValueError, match="unknown window"):
        DllmNativeRunner(model=ScriptedInfiller(["x"]), window="huge")


def test_marker_layout_is_in_document_order_not_id_order():
    """A call can precede the definition even though the definition has gap ID zero."""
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
    layout = marker_layout(inst.template, inst.holes)
    assert [hid for _, _, hid in layout] == [1, 0], (
        "hole 1's marker precedes hole 0's in the document"
    )
    assert [s for s, _, _ in layout] == sorted(s for s, _, _ in layout)


def test_marker_layout_rejects_a_missing_marker():
    inst = cc_instance()
    broken = inst.template.replace(marker(0), "")
    with pytest.raises(ValueError, match="missing from template"):
        marker_layout(broken, inst.holes)


def test_build_canvas_emits_the_requested_number_of_masks():
    canvas = build_canvas("abcdefgh", [(2, 4), (6, 7)], [3, 5], "#")
    assert canvas == "ab###ef#####h"


def test_build_canvas_refuses_a_slot_count_mismatch():
    with pytest.raises(ValueError, match="same length"):
        build_canvas("abc", [(0, 1)], [1, 2], "#")


def test_recover_fills_round_trips():
    ref = "hello WORLD goodbye MOON end"
    spans = [(6, 11), (20, 24)]
    out = "hello there goodbye luna end"
    fills, err = recover_fills(ref, spans, out)
    assert err is None and fills == ["there", "luna"]
    assert splice(ref, spans, fills) == out


def test_recover_fills_handles_a_span_at_the_very_end():
    ref = "value = OLD"
    fills, err = recover_fills(ref, [(8, 11)], "value = NEW")
    assert err is None and fills == ["NEW"]


def test_recover_fills_allows_an_empty_fill():
    ref = "a[X]b"
    fills, err = recover_fills(ref, [(2, 3)], "a[]b")
    assert err is None and fills == [""]


def test_recover_fills_rejects_a_changed_literal():
    """Reject any edit to text outside the masked regions."""
    ref = "keep THIS keep"
    fills, err = recover_fills(ref, [(5, 9)], "KEEP that keep")
    assert fills is None and "verbatim" in err


def test_infill_mode_is_selected_for_code_instances():
    assert DllmNativeRunner.mode_for(cc_instance()) == MODE_INFILL


def test_infill_succeeds_on_the_reference_document():
    inst = cc_instance()
    res = run(inst, ScriptedInfiller([gold_full_text(inst)]))
    assert res.success, res.final_reasons
    assert res.first_success_round == 1


def test_infill_reports_step_count_as_nfe_not_output_length():
    """Check the cost of filling multiple gaps in one call."""
    inst = cc_instance()
    res = run(inst, ScriptedInfiller([gold_full_text(inst)], steps=17))
    assert res.nfe == 17


def test_infill_rejects_a_model_that_disturbs_the_frozen_context():
    inst = cc_instance()
    tampered = gold_full_text(inst).replace("def main():", "def MAIN():")
    res = run(inst, ScriptedInfiller([tampered]))
    assert not res.success
    assert res.rounds and res.rounds[0].parse_ok is False


def test_infill_op_point_omits_the_window():
    """The window setting does not apply to infilling."""
    inst = cc_instance()
    res = run(inst, ScriptedInfiller([gold_full_text(inst)]), window="s3")
    assert "window" not in res.details["op_point"]


def test_op_point_never_carries_per_instance_canvas_size():
    """Instance-specific mask counts must not split a single series into separate points."""
    inst = cc_instance()
    res = run(inst, ScriptedInfiller([gold_full_text(inst)]))
    assert "canvas_tokens" not in res.details["op_point"]
    assert res.details["canvas"]["canvas_tokens"] > 0


def test_structural_instances_run_through_infill_mode():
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
    res = run(inst, ScriptedInfiller([gold_full_text(inst)]))
    assert res.success, res.final_reasons


def test_window_mode_is_selected_for_editing_instances():
    assert DllmNativeRunner.mode_for(dcb_instance()) == MODE_WINDOW


@pytest.mark.parametrize("size", WINDOW_SIZES)
def test_window_mode_succeeds_on_the_reference_document(size):
    inst = dcb_instance()
    res = run(inst, ScriptedInfiller([gold_full_text(inst)]), window=size)
    assert res.success, (size, res.final_reasons)


@pytest.mark.parametrize("size", WINDOW_SIZES)
def test_window_mode_records_ucr(size):
    inst = dcb_instance()
    res = run(inst, ScriptedInfiller([gold_full_text(inst)]), window=size)
    assert res.details["verify"]["ucr"] == 0.0, "the oracle changes only targets"


def test_only_the_targets_only_point_is_flagged_interface_constrained():
    inst = dcb_instance()
    for size in WINDOW_SIZES:
        res = run(inst, ScriptedInfiller([gold_full_text(inst)]), window=size)
        flagged = res.details["op_point"].get("interface_constrained", False)
        assert flagged is (size == "targets"), size


def test_collateral_damage_inside_a_wide_window_raises_ucr():
    """An edit inside a broad window can still change text outside the targets."""
    inst = dcb_instance()
    sloppy = gold_full_text(inst).replace("grew quickly", "grew extremely quickly")
    res = run(inst, ScriptedInfiller([sloppy]), window="full")
    assert res.details["verify"]["ucr"] > 0.0, "the damage must be measured"
    assert res.success, "but the rename was applied, so the task succeeded"


def test_damage_outside_a_narrow_canvas_is_a_contract_violation():
    """An edit outside the window prevents recovery of the fills."""
    inst = dcb_instance()
    sloppy = gold_full_text(inst).replace("grew quickly", "grew extremely quickly")
    res = run(inst, ScriptedInfiller([sloppy]), window="targets")
    assert not res.success
    assert res.rounds[0].parse_ok is False
    assert "verbatim" in res.rounds[0].reasons[0]
    assert "verify" not in res.details, "rejected before verification"


def test_target_only_edit_preserves_surrounding_text():
    """Restricting the window to the targets fixes the surrounding text."""
    inst = dcb_instance()
    res = run(inst, ScriptedInfiller([gold_full_text(inst)]), window="targets")
    assert res.success and res.details["verify"]["ucr"] == 0.0
    assert res.details["op_point"]["interface_constrained"] is True


def test_window_mode_returns_the_full_document():
    """The verifier needs the complete document after the edit."""
    inst = dcb_instance()
    res = run(inst, ScriptedInfiller([gold_full_text(inst)]), window="s1")
    assert res.success
    assert res.details["canvas"]["document_chars"] == len(inst.template)


def test_wider_windows_get_bigger_canvases():
    inst = dcb_instance()
    sizes = {}
    for size in WINDOW_SIZES:
        res = run(inst, ScriptedInfiller([gold_full_text(inst)]), window=size)
        sizes[size] = res.details["canvas"]["canvas_tokens"]
    assert sizes["targets"] < sizes["s1"] <= sizes["s3"] <= sizes["full"], sizes


def test_editing_instance_without_target_spans_is_an_error_row():
    inst = dcb_instance()
    inst.target_spans = []
    res = run(inst, ScriptedInfiller(["whatever"]))
    assert not res.success and res.stopped_by == "error"
    assert "target_spans" in res.final_reasons[0]


def test_budget_stops_the_run_before_a_round_it_cannot_pay_for():
    inst = cc_instance()
    runner = DllmNativeRunner(model=ScriptedInfiller([gold_full_text(inst)], steps=64))
    res = runner.run(inst, BudgetMeter(max_nfe=8))
    assert not res.success and res.stopped_by == "budget"
    assert res.nfe == 0, "a round we cannot afford must not be charged"


def test_a_model_without_a_mask_token_is_an_error_row_not_a_crash():
    from spanbench.runners.models import ScriptedModel

    inst = cc_instance()
    res = run(inst, ScriptedModel(["irrelevant"]))
    assert not res.success and res.stopped_by == "error"
    assert "mask_token" in res.final_reasons[0]


def test_editing_prompts_carry_the_instruction():
    """The prompt must specify both the original name and its replacement."""
    inst = dcb_instance()

    class Capture(ScriptedInfiller):
        seen = ""

        def generate(self, prompt, *, max_new_tokens=256):
            type(self).seen = prompt
            return super().generate(prompt, max_new_tokens=max_new_tokens)

    run(inst, Capture([gold_full_text(inst)]), window="s1")
    assert inst.verify["rename_to"] in Capture.seen
    assert inst.verify["original_surface"] in Capture.seen
    assert Capture.seen.startswith(inst.meta["instruction"])


def test_infilling_prompts_do_not_get_an_instruction_prefix():
    """Infilling uses the masked text alone."""
    inst = cc_instance()

    class Capture(ScriptedInfiller):
        seen = ""

        def generate(self, prompt, *, max_new_tokens=256):
            type(self).seen = prompt
            return super().generate(prompt, max_new_tokens=max_new_tokens)

    run(inst, Capture([gold_full_text(inst)]))
    assert Capture.seen.startswith(inst.template[:20])


def test_the_instruction_does_not_break_fill_recovery():
    """Recover fills only from the document after the instruction."""
    inst = dcb_instance()
    res = run(inst, ScriptedInfiller([gold_full_text(inst)]), window="s1")
    assert res.success, res.final_reasons
    assert res.details["canvas"]["document_chars"] == len(inst.template)


def test_window_canvas_is_sized_for_the_expected_text_not_the_current_text():
    """Allocate masks for the replacement, including when its length changes."""
    from spanbench.runners.dllm_native import _rename

    inst = dcb_instance()
    old, new = inst.verify["original_surface"], inst.verify["rename_to"]

    runner = DllmNativeRunner(model=ScriptedInfiller([gold_full_text(inst)]), window="full")
    _ref, _spans, slots, _ids = runner._plan(inst)

    doc = inst.template
    expected = _rename(doc, old, new)
    want = runner.model.count_tokens(expected)
    assert sum(slots) == want, "canvas must match the post-edit length"
    # In this example the replacement needs more tokens.
    assert want != runner.model.count_tokens(doc)


def test_no_slack_by_default():
    """No extra mask positions are needed by default."""
    assert DllmNativeRunner(model=ScriptedInfiller(["x"])).window_slack == 0.0


def test_rename_helper_respects_word_boundaries():
    from spanbench.runners.dllm_native import _rename

    assert _rename("Acme and Acmes", "Acme", "Corvus") == "Corvus and Acmes"


def test_window_prompts_show_the_original_document():
    """The prompt includes the original text hidden by the masks."""
    inst = dcb_instance()

    class Capture(ScriptedInfiller):
        seen = ""

        def generate(self, prompt, *, max_new_tokens=256):
            type(self).seen = prompt
            return super().generate(prompt, max_new_tokens=max_new_tokens)

    run(inst, Capture([gold_full_text(inst)]), window="s3")
    assert inst.template in Capture.seen, "original document must be visible"
    assert Capture.seen.startswith(inst.meta["instruction"])


def test_fill_recovery_survives_a_prompt_echoing_model():
    """When the sampler returns the prompt, skip its copy of the original document."""
    inst = dcb_instance()
    probe = DllmNativeRunner(model=ScriptedInfiller(["x"]), window="s1")
    header = probe._window_header(inst, inst.template)
    echoed = header + gold_full_text(inst)
    res = run(inst, ScriptedInfiller([echoed]), window="s1")
    assert res.success, res.final_reasons
    assert res.details["verify"]["ucr"] == 0.0
