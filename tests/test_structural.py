"""Test parameter lists and the argument lists at their call sites."""

import pytest

from spanbench.generation.carve_code import (
    COORD_SAME_VALUE,
    COORD_STRUCTURAL,
    VIEW_FS,
    VIEW_FT,
    build_instances,
    carve_signature,
    signature_candidates,
)
from spanbench.generation.schema import substitute
from spanbench.verifiers import verify
from spanbench.verifiers.structural import parse_args, parse_params

SRC = """def add(a, b):
    return a + b

def scale(x, factor):
    return x * factor

def main():
    return add(scale(2, 3), add(1, 1))
"""

TESTS = "assert main() == 8\nassert add(1, 2) == 3\nassert scale(2, 3) == 6\n"


def inst_for(name, policy=VIEW_FS):
    return carve_signature(
        SRC, name, tests=TESTS, entry="main", seed=0, source_tag="demo", policy=policy
    )


def test_parse_params_accepts_a_plain_list():
    names, err = parse_params("a, b")
    assert names == ["a", "b"] and err is None


@pytest.mark.parametrize("bad", ["a=1", "*args", "**kw", "a: int", "a, *, b"])
def test_parse_params_rejects_anything_but_positional(bad):
    """Restrict the signature to parameter lists with unambiguous boundaries."""
    names, err = parse_params(bad)
    assert names is None and err


def test_parse_params_rejects_duplicates():
    names, err = parse_params("a, a")
    assert names is None and "more than once" in err


def test_parse_args_counts_positional_and_keyword():
    parsed, err = parse_args("1, 2, c=3")
    assert parsed == (2, ["c"]) and err is None


def test_parse_args_allows_nested_calls():
    """`f(g(1), 2)` is two arguments, not three."""
    parsed, err = parse_args("scale(2, 3), add(1, 1)")
    assert parsed == (2, []) and err is None


@pytest.mark.parametrize("bad", ["*[1, 2]", "**{'a': 1}"])
def test_parse_args_rejects_unpacking(bad):
    """Skip unpacking when the number of arguments is unknown."""
    parsed, err = parse_args(bad)
    assert parsed is None and err


def test_parse_args_reports_a_syntax_error_rather_than_raising():
    parsed, err = parse_args("1, ,2")
    assert parsed is None and "argument list" in err


def test_signature_candidates_finds_functions_with_call_sites():
    by_name = {c.name: c for c in signature_candidates(SRC)}
    assert set(by_name) == {"add", "scale"}
    assert by_name["add"].params == ["a", "b"]


def test_nested_call_spans_are_dropped():
    """The inner and outer calls have overlapping argument lists."""
    add = next(c for c in signature_candidates(SRC) if c.name == "add")
    assert add.k == 2, "one signature + one non-nested call site"
    spans = add.spans
    for i, a in enumerate(spans):
        for b in spans[i + 1 :]:
            assert not (a[0] < b[1] and b[0] < a[1]), "holes must not overlap"


def test_zero_arg_functions_are_not_candidates():
    """A parameterless function has no parameter list to mask."""
    assert "main" not in {c.name for c in signature_candidates(SRC)}


def test_signature_candidates_filters_on_exact_k():
    assert all(c.k == 2 for c in signature_candidates(SRC, k=2))
    assert signature_candidates(SRC, k=7) == []


def test_functions_with_defaults_are_skipped():
    src = "def f(a, b=2):\n    return a + b\n\nf(1, 2)\n"
    assert signature_candidates(src) == []


def test_carve_signature_marks_hole_zero_as_the_definition():
    inst = inst_for("add")
    assert inst.holes[0]["role"] == "def"
    assert all(h["role"] == "use" for h in inst.holes[1:])
    assert inst.meta["coord_type"] == COORD_STRUCTURAL
    assert inst.verify["kind"] == "code_structural"


def test_carve_signature_records_the_view():
    assert inst_for("add", VIEW_FS).meta["view"] == "F-S"
    assert inst_for("add", VIEW_FT).meta["view"] == "F-T"


def test_carve_signature_is_a_star_by_construction():
    """Every call refers to the same definition."""
    assert inst_for("add").meta["topology"] == "star"


def test_the_gold_fills_reconstruct_the_original_source():
    inst = inst_for("add")
    fills = {h["id"]: SRC[h["start"] : h["end"]] for h in inst.holes}
    assert substitute(inst.template, fills) == SRC


# A call precedes the definition, so gap 0 is later in the source.
SRC_DEF_BELOW_USE = """def sd_calc(data):
    mean = avg_calc(data)
    return mean * 2


def avg_calc(ls):
    return sum(ls) / len(ls)
"""

TESTS_DEF_BELOW_USE = "assert avg_calc([2, 4]) == 3.0\nassert sd_calc([2, 4]) == 6.0\n"


def test_gold_fills_reconstruct_source_when_the_def_follows_its_call_site():
    inst = carve_signature(
        SRC_DEF_BELOW_USE,
        "avg_calc",
        tests=TESTS_DEF_BELOW_USE,
        entry="sd_calc",
        seed=0,
        source_tag="defbelow",
        policy=VIEW_FS,
    )
    fills = {h["id"]: SRC_DEF_BELOW_USE[h["start"] : h["end"]] for h in inst.holes}
    assert substitute(inst.template, fills) == SRC_DEF_BELOW_USE


def test_the_signature_hole_is_the_parameter_list_not_the_function_name():
    """Replacing one span must preserve the nearby function name."""
    inst = carve_signature(
        SRC_DEF_BELOW_USE,
        "avg_calc",
        tests=TESTS_DEF_BELOW_USE,
        entry="sd_calc",
        seed=0,
        source_tag="defbelow",
        policy=VIEW_FS,
    )
    assert inst.meta["gold_fills"]["0"] == "ls"
    assert "def avg_calc(" in inst.template
    assert inst.template.count("avg_calc") == 2, "the name must stay intact"


def test_the_def_below_use_instance_verifies_with_gold_fills():
    inst = carve_signature(
        SRC_DEF_BELOW_USE,
        "avg_calc",
        tests=TESTS_DEF_BELOW_USE,
        entry="sd_calc",
        seed=0,
        source_tag="defbelow",
        policy=VIEW_FS,
    )
    res = verify(inst, dict(inst.meta["gold_fills"]))
    assert res.ok, res.reasons


def test_carve_signature_rejects_a_non_candidate():
    with pytest.raises(ValueError, match="not a structural-agreement candidate"):
        inst_for("main")


def test_gold_fills_verify():
    inst = inst_for("add")
    assert verify(inst, {"0": "a, b", "1": "scale(2, 3), add(1, 1)"}).ok


def test_textually_different_fills_are_accepted():
    """The parameters and arguments can have different text and still agree."""
    inst = inst_for("scale")
    res = verify(inst, {"0": "x, factor", "1": "2, 3"})
    assert res.ok, res.reasons


def test_arity_mismatch_is_reported_with_both_counts():
    inst = inst_for("add")
    res = verify(inst, {"0": "a, b", "1": "scale(2, 3)"})
    assert not res.ok
    assert "1 argument" in res.reasons[0] and "2 parameter" in res.reasons[0]


def test_keyword_arguments_matching_the_signature_are_accepted():
    inst = inst_for("add")
    assert verify(inst, {"0": "a, b", "1": "a=scale(2, 3), b=add(1, 1)"}).ok


def test_keyword_arguments_the_signature_does_not_declare_are_rejected():
    """Each keyword must match a parameter name."""
    inst = inst_for("add")
    res = verify(inst, {"0": "a, b", "1": "x=1, y=2"})
    assert not res.ok and "does not declare" in res.reasons[0]


def test_an_unparseable_signature_short_circuits():
    """Report the missing signature before checking argument counts."""
    inst = inst_for("add")
    res = verify(inst, {"0": "a, b=1", "1": "1"})
    assert not res.ok and len(res.reasons) == 1
    assert "hole 0" in res.reasons[0]


def test_structurally_valid_but_wrong_fills_still_fail_the_tests():
    """A consistent argument count is insufficient if the body uses the old names."""
    inst = inst_for("add")
    res = verify(inst, {"0": "p, q", "1": "scale(2, 3), add(1, 1)"})
    assert not res.ok
    assert any("tests failed" in r for r in res.reasons)


def test_missing_fill_is_caught_before_parsing():
    inst = inst_for("add")
    res = verify(inst, {"0": "a, b"})
    assert not res.ok and "not filled" in res.reasons[0]


def test_build_instances_emits_both_coordination_types():
    insts = build_instances(SRC, tests=TESTS, entry="main", source_tag="demo", ks=(2,))
    assert {i.meta["coord_type"] for i in insts} == {COORD_SAME_VALUE, COORD_STRUCTURAL}


def test_structural_cells_are_never_emitted_at_k_1():
    """A structural case needs both a signature and a call."""
    insts = build_instances(SRC, tests=TESTS, entry="main", source_tag="demo", ks=(1,))
    assert all(i.meta["coord_type"] == COORD_SAME_VALUE for i in insts)
