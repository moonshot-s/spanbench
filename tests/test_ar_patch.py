"""Check that patches change only the requested character ranges."""

import json

from spanbench.generation.schema import Instance
from spanbench.runners import build_runner
from spanbench.runners.ar_repair import (
    ARRepairRunner,
    build_patch_prompt,
    build_propose_prompt,
    build_revise_prompt,
    parse_response,
    splice_patch,
)
from spanbench.runners.base import BudgetMeter
from spanbench.runners.models import ScriptedModel

DOC = (
    "Alan Shepard was an American astronaut. He was the first American "
    "in space. American history remembers him."
)


def loc_instance(ucr_max: float = 0.0) -> Instance:
    spans = []
    start = 0
    while True:
        i = DOC.find("American", start)
        if i < 0:
            break
        spans.append([i, i + len("American")])
        start = i + 1
    assert len(spans) == 3
    return Instance(
        task="dc_b",
        id="loc-test-0",
        template=DOC,
        holes=[],
        constraints=[],
        verify={
            "kind": "locality",
            "original_surface": "American",
            "rename_to": "Solace",
            "ucr_max": ucr_max,
        },
        meta={
            "instruction": "Rewrite the document, replacing every mention "
            "of 'American' with 'Solace'."
        },
        target_spans=spans,
    )


def test_patch_prompt_cuts_every_mention_and_asks_for_json():
    p = build_patch_prompt(loc_instance())
    assert "American" not in p.split("--- DOCUMENT ---")[1].split("--- END DOCUMENT ---")[0], (
        "no licensed mention may survive as text"
    )
    for i in range(3):
        assert f"<HOLE_{i}>" in p
    assert "JSON" in p and "'Solace'" in p


def test_propose_prompt_routes_on_the_patch_flag():
    inst = loc_instance()
    assert "Return only the rewritten document" in build_propose_prompt(inst)
    assert "JSON" in build_propose_prompt(inst, patch=True)


def test_revise_prompt_stays_in_patch_mode():
    p = build_revise_prompt(loc_instance(), '{"0": "Solace"}', "- stale", 1, patch=True)
    assert "JSON" in p and "REJECTED" in p and "stale" in p


def test_splice_handles_unequal_lengths_at_correct_offsets():
    inst = loc_instance()
    doc = splice_patch(inst, {"0": "X", "1": "a much longer replacement", "2": "Y"})
    assert "American" not in doc
    assert doc.startswith("Alan Shepard was an X astronaut.")
    assert "first a much longer replacement in space" in doc
    assert "Y history remembers him." in doc


def test_splice_keeps_original_surface_for_missing_holes():
    doc = splice_patch(loc_instance(), {"0": "Solace", "2": "Solace"})
    assert doc.count("American") == 1 and doc.count("Solace") == 2


def test_parse_patch_response_returns_a_full_document():
    inst = loc_instance()
    fills = json.dumps({"0": "Solace", "1": "Solace", "2": "Solace"})
    parsed, err = parse_response(inst, fills, patch=True)
    assert err is None and parsed == DOC.replace("American", "Solace")


def test_parse_patch_response_rejects_non_json():
    parsed, err = parse_response(loc_instance(), "Solace everywhere!", patch=True)
    assert parsed is None and "JSON" in err


def test_patch_run_succeeds_with_ucr_zero_by_construction():
    fills = json.dumps({"0": "Solace", "1": "Solace", "2": "Solace"})
    runner = build_runner("ar_patch", ScriptedModel([fills]), max_rounds=1)
    assert runner.name == "ar_patch" and runner.patch_locality
    result = runner.run(loc_instance(), BudgetMeter())
    assert result.success
    assert result.details["verify"]["ucr"] == 0.0
    assert result.details["verify"]["n_changed_outside"] == 0


def test_patch_run_failure_still_has_ucr_zero_and_a_stale_reason():
    fills = json.dumps({"0": "Solace", "1": "Solace"})  # hole 2 missing
    runner = ARRepairRunner(
        ScriptedModel([fills]), max_rounds=1, patch_locality=True, name="ar_patch"
    )
    result = runner.run(loc_instance(), BudgetMeter())
    assert not result.success
    assert any("remain" in r for r in result.final_reasons)
    assert result.details["verify"]["ucr"] == 0.0, (
        "even a failed patch must never touch text outside the spans"
    )


def test_repair_runner_locality_behaviour_is_unchanged_without_the_flag():
    edited = DOC.replace("American", "Solace")
    runner = build_runner("ar_repair", ScriptedModel([edited]), max_rounds=1)
    result = runner.run(loc_instance(), BudgetMeter())
    assert result.success and result.details["verify"]["ucr"] == 0.0
