"""Budget metering, response parsing, and the propose/verify/revise loop."""

import json

import pytest

from spanbench.generation import carve_code as cc
from spanbench.runners import build_runner
from spanbench.runners.ar_repair import (
    ARRepairRunner,
    _first_json_object,
    build_propose_prompt,
    build_revise_prompt,
    parse_response,
)
from spanbench.runners.base import BudgetExhausted, BudgetMeter
from spanbench.runners.models import DllmInfiller, ScriptedModel

SRC = "def f(nums):\n    acc = 0\n    for n in nums:\n        acc = acc + n\n    return acc\n"
TESTS = "assert f([1, 2, 3]) == 6"


def cc_instance():
    return cc.carve(SRC, "nums", tests=TESTS, entry="f", seed=0, source_tag="acc")


def test_meter_counts_and_caps():
    m = BudgetMeter(max_nfe=10)
    m.charge(4, new_tokens=3, prompt_tokens=100)
    assert m.nfe == 4 and m.calls == 1 and m.new_tokens == 3 and m.remaining == 6
    with pytest.raises(BudgetExhausted):
        m.charge(7)
    assert m.nfe == 4, "a refused charge must not be applied"


def test_meter_uncapped_still_counts():
    m = BudgetMeter()
    m.charge(1000)
    assert m.nfe == 1000 and m.remaining == float("inf") and m.can_afford(10**9)


def test_meter_rejects_negative_charge():
    with pytest.raises(ValueError):
        BudgetMeter().charge(-1)


def test_meter_snapshot_keys():
    snap = BudgetMeter(max_nfe=5).snapshot()
    assert set(snap) == {
        "nfe",
        "calls",
        "new_tokens",
        "prompt_tokens",
        "max_nfe",
        "wall_time_s",
    }


def test_exact_budget_is_affordable():
    m = BudgetMeter(max_nfe=5)
    m.charge(5)
    assert m.nfe == 5 and not m.can_afford(1)


def test_scripted_model_advances_then_repeats():
    m = ScriptedModel(["a", "b"])
    assert [m.generate("p").text for _ in range(4)] == ["a", "b", "b", "b"]


def test_scripted_model_reports_ar_like_nfe():
    g = ScriptedModel(["x" * 40]).generate("prompt")
    assert g.nfe == 1 + g.new_tokens, "prefill plus one forward per token"


def test_scripted_model_fixed_nfe_override():
    assert ScriptedModel(["xyz"], nfe_per_call=7).generate("p").nfe == 7


def test_scripted_model_needs_a_response():
    with pytest.raises(ValueError):
        ScriptedModel([]).generate("p")


@pytest.mark.parametrize(
    "model_id",
    [
        "inclusionAI/LLaDA2.0-mini",
        "inclusionAI/LLaDA2.0-flash",
        "inclusionAI/LLaDA2.1-flash",
        "some-org/llada2_0-custom",
    ],
)
def test_dllm_infiller_refuses_llada2(model_id):
    """Reject unsupported LLaDA model names before loading weights."""
    with pytest.raises(NotImplementedError, match="block-diffusion"):
        DllmInfiller(model_id)


@pytest.mark.parametrize(
    "text,want",
    [
        ('{"0": "xs", "1": "xs"}', {"0": "xs", "1": "xs"}),
        ('prefix {"0": "xs", "1": "xs"} suffix', {"0": "xs", "1": "xs"}),
        ('```json\n{"0": "xs", "1": "xs"}\n```', {"0": "xs", "1": "xs"}),
        ('{"0": "a}b", "1": "a}b"}', {"0": "a}b", "1": "a}b"}),  # brace in string
        ('{"0": "back\\\\slash", "1": "x"}', {"0": "back\\slash", "1": "x"}),
        ('not json {broken, {"0": "xs", "1": "xs"}', {"0": "xs", "1": "xs"}),
        ('{"outer": {"0": "xs"}}', {"outer": {"0": "xs"}}),
    ],
)
def test_json_extraction(text, want):
    got = _first_json_object(text)
    assert got == want


def test_parse_response_coerces_keys_and_values():
    parsed, err = parse_response(cc_instance(), '{"0": "xs", "1": 5}')
    assert err is None and parsed == {"0": "xs", "1": "5"}


def test_parse_response_reports_missing_json():
    parsed, err = parse_response(cc_instance(), "invalid response")
    assert parsed is None and "no JSON object" in err


def test_parse_response_locality_strips_fences():
    inst = cc_instance()
    inst.verify["kind"] = "locality"
    parsed, err = parse_response(inst, "```\nhello world\n```")
    assert err is None and parsed == "hello world"


def test_parse_response_locality_rejects_empty():
    inst = cc_instance()
    inst.verify["kind"] = "locality"
    parsed, err = parse_response(inst, "   \n  ")
    assert parsed is None and "empty" in err


def test_propose_prompt_states_the_equality_constraint_and_canvas():
    p = build_propose_prompt(cc_instance())
    assert "SAME" in p and "<HOLE_0>" in p and "JSON" in p
    assert "4 tokens" in p, "the fixed canvas length must be stated"


def test_revise_prompt_includes_the_previous_attempt_and_feedback():
    p = build_revise_prompt(cc_instance(), '{"0": "xs", "1": "ys"}', "- holes disagree", 1)
    assert "REJECTED" in p and "holes disagree" in p and '{"0": "xs", "1": "ys"}' in p


def test_success_on_first_round():
    r = ARRepairRunner(ScriptedModel(['{"0": "xs", "1": "xs"}'])).run(
        cc_instance(), BudgetMeter(max_nfe=500)
    )
    assert r.success and r.first_success_round == 1 and r.stopped_by == "verified"
    assert len(r.rounds) == 1 and r.rounds[0].ok


def test_repair_recovers_on_round_two_and_logs_both():
    r = ARRepairRunner(ScriptedModel(['{"0": "xs", "1": "ys"}', '{"0": "xs", "1": "xs"}'])).run(
        cc_instance(), BudgetMeter(max_nfe=500)
    )
    assert r.success and r.first_success_round == 2
    assert [rd.ok for rd in r.rounds] == [False, True]
    assert r.rounds[0].nfe_cumulative < r.rounds[1].nfe_cumulative
    assert any("SAME" in reason for reason in r.rounds[0].reasons)


def test_round_cap_stops_the_loop():
    r = ARRepairRunner(ScriptedModel(['{"0": "xs", "1": "ys"}']), max_rounds=3).run(
        cc_instance(), BudgetMeter(max_nfe=10**6)
    )
    assert not r.success and r.stopped_by == "rounds" and len(r.rounds) == 3
    assert r.first_success_round is None


def test_budget_cap_stops_the_loop_before_a_partial_generation():
    r = ARRepairRunner(ScriptedModel(['{"0": "xs", "1": "ys"}'])).run(
        cc_instance(), BudgetMeter(max_nfe=8)
    )
    assert not r.success and r.stopped_by == "budget"
    assert r.nfe <= 8, "the cap must never be exceeded"


def test_zero_budget_yields_no_rounds():
    r = ARRepairRunner(ScriptedModel(['{"0": "xs"}'])).run(
        cc_instance(), BudgetMeter(max_nfe=0)
    )
    assert not r.success and r.stopped_by == "budget" and r.rounds == []


def test_unparseable_output_is_fed_back_not_crashed():
    r = ARRepairRunner(ScriptedModel(["I refuse.", '{"0": "xs", "1": "xs"}'])).run(
        cc_instance(), BudgetMeter(max_nfe=500)
    )
    assert r.success and r.first_success_round == 2
    assert r.rounds[0].parse_ok is False


def test_adapter_exception_is_recorded_not_raised():
    class Boom:
        name = "boom"

        def generate(self, prompt, *, max_new_tokens=256):
            raise RuntimeError("cuda melted")

    r = ARRepairRunner(Boom()).run(cc_instance(), BudgetMeter(max_nfe=100))
    assert not r.success and r.stopped_by == "error"
    assert "cuda melted" in r.final_reasons[0]


def test_failing_tests_are_reported_as_feedback():
    """A name can satisfy the equality constraint and still break the program."""
    inst = cc.carve(
        SRC,
        "acc",
        tests=TESTS,
        entry="f",
        seed=0,
        source_tag="acc",
        policy=cc.MaskPolicy(mode="constant_per_hole", per_hole=2),
    )
    # Shadow an existing parameter to change the program's behavior.
    r = ARRepairRunner(
        ScriptedModel([json.dumps({str(h["id"]): "nums" for h in inst.holes})]), max_rounds=1
    ).run(inst, BudgetMeter(max_nfe=10**6))
    assert not r.success
    assert any(
        "test" in reason.lower() or "parse" in reason.lower() for reason in r.final_reasons
    )


def test_result_dict_is_json_serializable_and_complete():
    r = ARRepairRunner(ScriptedModel(['{"0": "xs", "1": "xs"}'])).run(
        cc_instance(), BudgetMeter(max_nfe=500)
    )
    d = r.as_dict()
    json.dumps(d)
    for key in (
        "instance_id",
        "runner",
        "model",
        "success",
        "nfe",
        "wall_time_s",
        "n_rounds",
        "first_success_round",
        "stopped_by",
        "rounds",
        "details",
    ):
        assert key in d
    assert d["details"]["meter"]["nfe"] == r.nfe
    assert r.wall_time_s >= 0


def test_registry_ar_single_disables_repair():
    model = ScriptedModel(['{"0": "xs", "1": "ys"}', '{"0": "xs", "1": "xs"}'])
    r = build_runner("ar_single", model).run(cc_instance(), BudgetMeter(max_nfe=500))
    assert not r.success and len(r.rounds) == 1 and r.runner == "ar_single"


def test_registry_rejects_unknown_runner():
    with pytest.raises(KeyError):
        build_runner("nope", ScriptedModel(["x"]))


def test_chat_spec_selects_template(monkeypatch):
    """Check the requested template without loading a tokenizer or model."""
    from spanbench.harness import build_model_factory
    from spanbench.runners.models import HFCausalLM

    monkeypatch.setattr(HFCausalLM, "__post_init__", lambda self: None)
    chat = build_model_factory("chat:example")(None)
    raw = build_model_factory("hf:example")(None)
    assert chat.model_id == raw.model_id == "example"
    assert chat.chat and not raw.chat
