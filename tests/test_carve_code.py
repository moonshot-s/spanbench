"""Test Python gap selection, mask counts and recorded source positions."""

import ast

import pytest

from spanbench.generation.carve_code import (
    MASK_BUDGET,
    MaskPolicy,
    build_instances,
    candidate_names,
    candidates,
    carve,
    coverage,
    estimate_tokens,
    name_sites,
)
from spanbench.generation.geometry import DistanceBins, measure
from spanbench.generation.schema import render_canvas, substitute
from spanbench.taskids import VALID_K, parse_task_id

# One source with names at every k in VALID_K, and both topologies.
SRC = """\
def alpha(seed):
    hub = seed
    a = hub + 1
    b = hub + 2
    c = hub + 3
    d = hub + 4
    e = hub + 5
    f = hub + 6
    g = hub + 7
    quad = seed
    p = quad + 1
    q = quad + 2
    r = quad + 3
    pair = seed
    v = pair
    total = 0
    total = total + a
    return total + a + b + c + d + e + f + g + p + q + r + v


def unused_helper(w):
    return w
"""


def sites_of(name):
    return [(s.start, s.end) for s in name_sites(SRC, name)]


@pytest.mark.parametrize("k", VALID_K)
def test_mask_budget_is_constant_across_k(k):
    """The F-T allocation must total eight slots at every supported gap count."""
    slots = MaskPolicy().slots(k, "name")
    assert len(slots) == k
    assert sum(slots) == MASK_BUDGET
    assert len(set(slots)) == 1, "slots must be split evenly, or k cells differ in shape"


def test_constant_total_refuses_indivisible_k():
    with pytest.raises(ValueError, match="not divisible"):
        MaskPolicy().slots(3, "name")


@pytest.mark.parametrize("k", [1, 2, 3, 4, 8])
def test_constant_per_hole_scales_with_k(k):
    p = MaskPolicy(mode="constant_per_hole", per_hole=2)
    assert p.slots(k, "name") == [2] * k
    assert sum(p.slots(k, "name")) == 2 * k


def test_oracle_policy_tracks_gold_length():
    p = MaskPolicy(mode="oracle")
    assert p.slots(2, "x") == [estimate_tokens("x")] * 2
    assert p.slots(2, "a_very_long_identifier_name")[0] > p.slots(2, "x")[0]


def test_unknown_policy_mode_raises():
    with pytest.raises(ValueError, match="unknown mask policy"):
        MaskPolicy(mode="nope").slots(2, "x")


def test_carved_instance_reports_constant_budget():
    got = {}
    for name, k in [("hub", 8), ("quad", 4), ("pair", 2)]:
        inst = carve(SRC, name, tests="pass", entry="alpha", seed=0, source_tag="s")
        got[name] = inst.meta["masked_tokens_total"]
    assert set(got.values()) == {MASK_BUDGET}


def test_name_sites_finds_def_and_uses():
    assert len(sites_of("pair")) == 2  # one binding + one read
    assert len(sites_of("hub")) == 8  # one binding + seven reads
    roles = [s.role for s in name_sites(SRC, "hub")]
    assert roles.count("def") == 1 and roles.count("use") == 7


def test_name_sites_ignores_strings_and_comments():
    src = 'x = 1\n# x is a comment\ns = "x"\ny = x\n'
    assert len(name_sites(src, "x")) == 2  # the binding and the real read


def test_star_vs_chain_topology():
    """Multiple bindings of total form a chain."""
    by_name = {c.name: c for c in candidates(SRC, topology=None)}
    assert by_name["hub"].topology == "star"
    assert by_name["total"].topology == "chain"
    assert by_name["alpha"].topology == "star"


def test_candidates_filters_to_exact_k():
    for k in (2, 4):
        for c in candidates(SRC, k=k):
            assert c.k == k, "masking a subset would pin the answer to the gold name"


def test_candidates_prefers_functions_then_vars_then_args():
    kinds = [c.kind for c in candidates(SRC, k=None, topology=None)]
    rank = {"function": 0, "class": 1, "variable": 2, "arg": 3}
    assert kinds == sorted(kinds, key=lambda x: rank[x])


def test_candidates_default_excludes_chains():
    assert "total" not in {c.name for c in candidates(SRC)}


def test_candidates_is_deterministic():
    assert [c.name for c in candidates(SRC)] == [c.name for c in candidates(SRC)]


def test_candidate_names_matches_site_counts():
    """Check the name-only helper against the same site counts."""
    names = candidate_names(SRC, min_uses=2, max_uses=6)
    assert "quad" in names and "hub" not in names  # The name hub occurs eight times.


def test_regime_thresholds():
    bins = DistanceBins(near=40, mid=200)
    assert bins.classify(10) == "near"
    assert bins.classify(40) == "near"  # inclusive upper bound
    assert bins.classify(41) == "mid"
    assert bins.classify(200) == "mid"
    assert bins.classify(201) == "far"


def test_single_site_has_no_gaps_and_lands_near():
    g = measure("abcdef", [(0, 3)])
    assert g.k == 1 and g.gaps == [] and g.min_gap == 0 and g.median_gap == 0.0
    assert g.regime == "near", "the k=1 control must be a well-defined cell"


def test_measure_is_order_insensitive():
    a = measure(SRC, sites_of("hub"))
    b = measure(SRC, list(reversed(sites_of("hub"))))
    assert a == b


def test_measure_rejects_empty():
    with pytest.raises(ValueError):
        measure(SRC, [])


def test_extent_grows_with_spread():
    near = measure(SRC, [(0, 3), (5, 8)])
    far = measure(SRC, [(0, 3), (len(SRC) - 4, len(SRC) - 1)])
    assert near.extent < far.extent
    assert near.regime == "near" and far.regime == "far"


@pytest.mark.parametrize("name", ["hub", "quad", "pair", "alpha"])
def test_template_refills_to_original_source(name):
    """Restore the original source exactly with the reference fills."""
    inst = carve(SRC, name, tests="pass", entry="alpha", seed=0, source_tag="s")
    fills = {h["id"]: inst.meta["gold_name"] for h in inst.holes}
    assert substitute(inst.template, fills) == SRC


def test_template_has_one_marker_per_hole():
    inst = carve(SRC, "hub", tests="pass", entry="alpha", seed=0, source_tag="s")
    for h in inst.holes:
        assert inst.template.count(f"<HOLE_{h['id']}>") == 1
    assert len(inst.holes) == 8


def test_holes_record_original_offsets():
    inst = carve(SRC, "pair", tests="pass", entry="alpha", seed=0, source_tag="s")
    for h in inst.holes:
        assert SRC[h["start"] : h["end"]] == "pair"
        assert h["gold_len"] == len("pair")


def test_render_canvas_expands_to_declared_slot_count():
    inst = carve(SRC, "hub", tests="pass", entry="alpha", seed=0, source_tag="s")
    rendered = render_canvas(inst.template, inst.holes, "[M]")
    assert "<HOLE_" not in rendered
    assert rendered.count("[M]") == inst.meta["masked_tokens_total"] == MASK_BUDGET


def test_filled_template_is_valid_python():
    inst = carve(SRC, "quad", tests="pass", entry="alpha", seed=0, source_tag="s")
    ast.parse(substitute(inst.template, {h["id"]: "renamed" for h in inst.holes}))


def test_full_mask_is_name_agnostic():
    inst = carve(SRC, "hub", tests="pass", entry="alpha", seed=0, source_tag="s")
    types = {c["type"] for c in inst.constraints}
    assert types == {"equal", "python_identifier"}
    assert inst.meta["partial_mask"] is False


def test_partial_mask_pins_the_answer():
    """A visible occurrence fixes the name."""
    inst = carve(
        SRC,
        "hub",
        tests="pass",
        entry="alpha",
        seed=0,
        source_tag="s",
        family="IX",
        tag="partialmask",
        mask_sites=[0, 1],
        policy=MaskPolicy(mode="constant_per_hole"),
    )
    exact = [c for c in inst.constraints if c["type"] == "exact"]
    assert exact and exact[0]["value"] == "hub"
    assert inst.meta["partial_mask"] is True
    assert inst.meta["k"] == 2 and inst.meta["n_sites_total"] == 8
    assert parse_task_id(inst.id).family == "IX"


def test_mask_sites_out_of_range_raises():
    with pytest.raises(ValueError, match="out of range"):
        carve(
            SRC, "pair", tests="pass", entry="alpha", seed=0, source_tag="s", mask_sites=[0, 99]
        )


def test_meta_carries_every_nuisance_variable():
    inst = carve(SRC, "hub", tests="pass", entry="alpha", seed=0, source_tag="s")
    for key in (
        "masked_tokens_total",
        "span_lens",
        "distances",
        "topology",
        "canvas_tokens",
        "mask_policy",
        "regime",
        "kind",
        "n_sites_total",
        "source_chars",
        "source_lines",
        "k",
    ):
        assert key in inst.meta, f"missing nuisance variable {key}"
    assert inst.meta["span_lens"] == [len("hub")] * 8
    for key in ("gaps", "line_gaps", "extent", "min_gap", "max_gap", "median_gap", "regime"):
        assert key in inst.meta["distances"]


def test_id_agrees_with_meta():
    inst = carve(SRC, "quad", tests="pass", entry="alpha", seed=0, source_tag="mysrc")
    tid = parse_task_id(inst.id)
    assert tid.k == inst.meta["k"] and tid.regime == inst.meta["regime"]
    assert tid.slug == "mysrc"


def test_public_strips_the_gold_answer():
    inst = carve(SRC, "hub", tests="pass", entry="alpha", seed=0, source_tag="s")
    assert "gold_name" in inst.meta
    pub = inst.public()
    assert not any(key.startswith("gold") for key in pub.meta)
    assert pub.template == inst.template


def test_carve_unknown_name_raises():
    with pytest.raises(ValueError, match="not found"):
        carve(SRC, "no_such_name", tests="pass", entry="alpha", seed=0, source_tag="s")


def test_build_instances_is_stratified_and_unique():
    insts = build_instances(SRC, tests="pass", entry="alpha", source_tag="s", per_stratum=2)
    assert insts
    assert len({i.id for i in insts}) == len(insts), "ids must be unique"
    for inst in insts:
        assert inst.meta["topology"] == "star"
        assert inst.meta["k"] in VALID_K
        # The F-S allocation grows with the number of gaps.
        if inst.meta["view"] == "F-T":
            assert inst.meta["masked_tokens_total"] == MASK_BUDGET
            assert inst.meta["exact_total"] is True
        else:
            assert inst.meta["view"] == "F-S"
            assert inst.meta["masked_tokens_total"] == 3 * inst.meta["k"]
    cells = coverage(insts)
    assert all(v > 0 for v in cells.values())


def test_build_instances_emits_both_views():
    insts = build_instances(SRC, tests="pass", entry="alpha", source_tag="s")
    assert {i.meta["view"] for i in insts} == {"F-S", "F-T"}


def test_build_instances_pairs_the_views_on_the_same_cells():
    """Compare the same task groups under both mask rules."""
    insts = build_instances(SRC, tests="pass", entry="alpha", source_tag="s", per_stratum=2)

    def cells(view):
        return {
            (i.meta["coord_type"], i.meta["k"], i.meta["regime"])
            for i in insts
            if i.meta["view"] == view
        }

    assert cells("F-S") == cells("F-T")


def test_single_policy_overrides_the_view_sweep():
    """An explicit policy selects one mask rule."""
    insts = build_instances(
        SRC,
        tests="pass",
        entry="alpha",
        source_tag="s",
        policy=MaskPolicy(mode="constant_per_hole", per_hole=2),
    )
    assert {i.meta["view"] for i in insts} == {"F-S"}
    assert all(i.meta["masked_tokens_total"] == 2 * i.meta["k"] for i in insts)


def test_build_instances_skips_indivisible_k():
    """The eight-slot budget cannot be divided equally among three sites."""
    assert len(sites_of("a")) == 3
    insts = build_instances(SRC, tests="pass", entry="alpha", source_tag="s")
    assert all(i.meta["k"] in VALID_K for i in insts)
    assert "a" not in {i.meta["gold_name"] for i in insts}


def test_a_name_the_tests_call_cannot_form_an_equality_cell():
    """A test that calls the function by name can rule out a consistent rename."""
    src = "def entry(x):\n    return x + 1\n"
    with pytest.raises(ValueError, match="referenced by the tests"):
        carve(
            src,
            "entry",
            tests="assert entry(1) == 2\n",
            entry="entry",
            seed=0,
            source_tag="t",
            policy=MaskPolicy(mode="constant_per_hole", per_hole=3),
        )


def test_build_instances_excludes_test_referenced_names():
    insts = build_instances(
        SRC, tests="assert alpha(1) == 2\npass\n", entry="alpha", source_tag="s"
    )
    assert all(
        i.meta["gold_name"] != "alpha" for i in insts if i.meta["coord_type"] == "same_value"
    )


def test_partial_masks_may_still_use_test_referenced_names():
    """Partial masks require the original name, so tests may refer to it."""
    src = (
        "def entry(x):\n    return helper(x)\n\n"
        "def helper(x):\n    return x + 1\n\n"
        "y = entry(1)\n"
    )
    inst = carve(
        src,
        "entry",
        tests="assert entry(1) == 2\n",
        entry="entry",
        seed=0,
        source_tag="t",
        mask_sites=[0],
        policy=MaskPolicy(mode="constant_per_hole", per_hole=3),
    )
    assert any(c["type"] == "exact" for c in inst.constraints)
