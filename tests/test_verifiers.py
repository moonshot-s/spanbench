"""Test constraint checking, prose verification and Python execution in a subprocess."""

import pytest

from spanbench.generation import carve_code as cc
from spanbench.generation import carve_prose as cp
from spanbench.verifiers import verify
from spanbench.verifiers.code import run_code_tests
from spanbench.verifiers.constraints import check_constraints

SRC = "def f(nums):\n    acc = 0\n    for n in nums:\n        acc = acc + n\n    return acc\n"
TESTS = "assert f([1, 2, 3]) == 6"


def inst():
    return cc.carve(SRC, "nums", tests=TESTS, entry="f", seed=0, source_tag="acc")


def test_consistent_valid_fill_passes():
    assert verify(inst(), {0: "xs", 1: "xs"}).ok


def test_name_agnostic_any_identifier_works():
    for name in ("xs", "values", "_v", "Θ"):
        assert verify(inst(), {0: name, 1: name}).ok, name


def test_inconsistent_fills_fail_with_both_values_named():
    r = verify(inst(), {0: "xs", 1: "ys"})
    assert not r.ok and "'xs'" in r.reasons[0] and "'ys'" in r.reasons[0]


@pytest.mark.parametrize("bad", ["class", "def", "return", "None", "True"])
def test_keywords_rejected(bad):
    r = verify(inst(), {0: bad, 1: bad})
    assert not r.ok and "keyword" in r.reasons[0]


@pytest.mark.parametrize("bad", ["2bad", "has space", "has-dash", "x.y", ""])
def test_non_identifiers_rejected(bad):
    assert not verify(inst(), {0: bad, 1: bad}).ok


def test_missing_hole_is_named():
    r = verify(inst(), {0: "xs"})
    assert not r.ok and "[1]" in r.reasons[0]


def test_unknown_hole_id_is_named():
    r = verify(inst(), {0: "xs", 1: "xs", 7: "zz"})
    assert not r.ok and "7" in r.reasons[0]


def test_string_keys_accepted():
    assert verify(inst(), {"0": "xs", "1": "xs"}).ok


def test_wrong_response_type_is_rejected():
    r = verify(inst(), "just a string")
    assert not r.ok and "mapping" in r.reasons[0]


def test_unknown_constraint_type_fails_loudly():
    """Reject unrecognized constraints."""
    i = inst()
    i.constraints = [{"type": "definitely_not_a_constraint", "holes": [0, 1]}]
    r = check_constraints(i, {0: "xs", 1: "xs"})
    assert not r.ok and "unknown constraint" in r.reasons[0]


def test_unknown_verify_kind_fails_loudly():
    i = inst()
    i.verify = {"kind": "telepathy"}
    r = verify(i, {0: "xs", 1: "xs"})
    assert not r.ok and "unknown verify kind" in r.reasons[0]


def test_broken_program_reports_a_syntax_error_not_an_exit_code():
    i = cc.carve(
        SRC,
        "acc",
        tests=TESTS,
        entry="f",
        seed=0,
        source_tag="acc",
        policy=cc.MaskPolicy(mode="constant_per_hole"),
    )
    r = run_code_tests(i, {h["id"]: "class" for h in i.holes})
    assert not r.ok and "does not parse" in r.reasons[0]


def test_unfilled_marker_is_caught():
    i = inst()
    r = run_code_tests(i, {0: "xs"})
    assert not r.ok and "unfilled" in r.reasons[0]


def test_failing_assertion_surfaces_stderr():
    i = cc.carve(
        SRC, "nums", tests="assert f([1, 2]) == 99", entry="f", seed=0, source_tag="acc"
    )
    r = verify(i, {0: "xs", 1: "xs"})
    assert not r.ok
    assert "AssertionError" in r.reasons[0] or "exit" in r.reasons[0]
    assert r.details["returncode"] != 0


def test_infinite_loop_hits_the_timeout():
    i = cc.carve(
        SRC, "nums", tests="while True:\n    pass", entry="f", seed=0, source_tag="acc"
    )
    r = verify(i, {0: "xs", 1: "xs"}, timeout=1.0)
    assert not r.ok and r.details.get("timeout") is True


def test_details_carry_the_filled_source_for_failure_analysis():
    i = cc.carve(SRC, "nums", tests="assert False", entry="f", seed=0, source_tag="acc")
    r = verify(i, {0: "xs", 1: "xs"})
    assert "def f(xs):" in r.details["filled_source"]


DOC = "Acme has approved the Q3 budget. Please forward the Acme roadmap on Friday.\n"


def acme_cluster():
    return [c for c in cp.find_mentions(DOC, min_k=2) if c.surface == "Acme"][0]


def test_dc_a_needs_no_execution():
    i = cp.carve_dc_a(
        DOC,
        acme_cluster(),
        seed=0,
        source_tag="memo",
        policy=cc.MaskPolicy(mode="constant_per_hole"),
    )
    r = verify(i, {h["id"]: "Brightline" for h in i.holes})
    assert r.ok and "returncode" not in r.details


def test_locality_requires_a_document_string():
    i = cp.carve_dc_b(DOC, acme_cluster(), seed=0, source_tag="memo")
    r = verify(i, {0: "Brightline"})
    assert not r.ok and "full edited document" in r.reasons[0]


def test_locality_reports_ucr_details():
    i = cp.carve_dc_b(DOC, acme_cluster(), seed=0, source_tag="memo")
    new = i.verify["rename_to"]
    r = verify(i, DOC.replace("Acme", new).replace("Friday", "Monday"))
    assert r.ok, "the rename was applied; UCR is reported, not gated"
    assert r.details["ucr"] > 0
    for key in (
        "ucr",
        "n_outside",
        "n_changed_outside",
        "n_new_surface",
        "n_stale_surface",
        "n_expected",
    ):
        assert key in r.details
    assert "Friday" in r.details["changed_outside_tokens"]


def test_word_boundary_stale_check():
    """A longer word containing the old name is a separate word."""
    i = cp.carve_dc_b(DOC, acme_cluster(), seed=0, source_tag="memo")
    new = i.verify["rename_to"]
    assert verify(i, DOC.replace("Acme", new)).ok


def test_a_leading_space_from_the_tokenizer_does_not_fail_the_instance():
    """A tokenizer can attach leading whitespace to an otherwise correct identifier."""
    from spanbench.generation.carve_code import VIEW_FS, carve
    from spanbench.verifiers import verify

    src = "def helper(n):\n    return n + 1\n\n\ndef main():\n    return helper(1)\n"
    inst = carve(
        src,
        "helper",
        tests="assert main() == 2\n",
        entry="main",
        seed=0,
        source_tag="t",
        policy=VIEW_FS,
    )
    fills = {str(h["id"]): " renamed_helper" for h in inst.holes}
    res = verify(inst, fills)
    assert res.ok, res.reasons


def test_normalization_keeps_holes_comparable_to_each_other():
    """Compare fills after trimming the whitespace at each end."""
    from spanbench.generation.carve_code import VIEW_FS, carve
    from spanbench.verifiers import verify

    src = "def helper(n):\n    return n + 1\n\n\ndef main():\n    return helper(1)\n"
    inst = carve(
        src,
        "helper",
        tests="assert main() == 2\n",
        entry="main",
        seed=0,
        source_tag="t",
        policy=VIEW_FS,
    )
    ids = [str(h["id"]) for h in inst.holes]
    fills = {i: (" thing" if n % 2 else "thing\n") for n, i in enumerate(ids)}
    assert verify(inst, fills).ok


def test_a_fill_of_only_whitespace_is_still_rejected():
    """A whitespace-only fill is still empty."""
    from spanbench.generation.carve_code import VIEW_FS, carve
    from spanbench.verifiers import verify

    src = "def helper(n):\n    return n + 1\n\n\ndef main():\n    return helper(1)\n"
    inst = carve(
        src,
        "helper",
        tests="assert main() == 2\n",
        entry="main",
        seed=0,
        source_tag="t",
        policy=VIEW_FS,
    )
    res = verify(inst, {str(h["id"]): "   " for h in inst.holes})
    assert not res.ok and "empty" in res.reasons[0]


def test_normalization_reaches_the_executed_program():
    """Pass the same trimmed text to the constraint checker and the program tests."""
    from spanbench.generation.carve_code import VIEW_FS, carve
    from spanbench.verifiers import verify

    src = "def helper(n):\n    return n + 1\n\n\ndef main():\n    return helper(1)\n"
    inst = carve(
        src,
        "helper",
        tests="assert main() == 2\n",
        entry="main",
        seed=0,
        source_tag="t",
        policy=VIEW_FS,
    )
    res = verify(inst, {str(h["id"]): "  spaced_name  " for h in inst.holes})
    assert res.ok
    assert "def spaced_name(" in res.details["filled_source"]


def test_structural_fills_keep_their_internal_spacing():
    """Preserve spaces within a fill."""
    from spanbench.verifiers import normalize_fills

    assert normalize_fills({"0": "  a, b  "})["0"] == "a, b"
