"""Test how the prose builder detects names and marks replacement sites."""

import pytest

from spanbench.generation.carve_code import MASK_BUDGET, MaskPolicy
from spanbench.generation.carve_prose import (
    _RENAME_POOL,
    build_instances,
    carve_dc_a,
    carve_dc_b,
    find_mentions,
    pick_rename,
)
from spanbench.generation.schema import Instance, render_canvas, substitute
from spanbench.taskids import parse_task_id
from spanbench.verifiers import verify

DOC = (
    "Subject: Q3 planning for Acme\n\n"
    "Dear Rivera,\n\n"
    "Acme has approved the Q3 budget. Please forward the Acme roadmap to "
    "Rivera before Friday so that the Q3 review can proceed. The NDA with "
    "Acme is already signed, and Rivera has a copy.\n\n"
    "Thanks,\nMorgan\n"
)


def cluster(surface, doc=DOC, **kw):
    matches = [c for c in find_mentions(doc, min_k=1, **kw) if c.surface == surface]
    assert matches, f"no cluster for {surface!r}"
    return matches[0]


def test_finds_repeated_entities_with_right_counts():
    counts = {c.surface: c.k for c in find_mentions(DOC, min_k=1)}
    assert counts["Acme"] == 4
    assert counts["Rivera"] == 3
    assert counts["Q3"] == 3


def test_sentence_initial_common_words_are_rejected():
    """'Please', 'The', 'Dear', 'Thanks' are capitalized but not entities."""
    surfaces = {c.surface for c in find_mentions(DOC, min_k=1)}
    for word in ("Please", "The", "Dear", "Thanks", "Subject"):
        assert word not in surfaces


def test_acronyms_and_alphanumeric_codes_are_entities():
    surfaces = {c.surface for c in find_mentions(DOC, min_k=1)}
    assert "NDA" in surfaces  # ALLCAPS
    assert "Q3" in surfaces  # letter+digit


def test_lowercase_words_are_never_entities():
    for c in find_mentions(DOC, min_k=1):
        assert c.surface[0].isupper()


def test_multiword_mentions_merge():
    doc = "Acme Corp shipped it. Later, Acme Corp filed. Acme Corp won.\n"
    surfaces = {c.surface: c.k for c in find_mentions(doc, min_k=1)}
    assert surfaces.get("Acme Corp") == 3
    assert "Acme" not in surfaces, "the bare head should not be split out"


def test_exact_match_does_not_link_aliases():
    """A single word and a longer company name form distinct groups."""
    doc = "Acme Corp shipped it. Acme shipped it again. Acme is fine.\n"
    surfaces = {c.surface: c.k for c in find_mentions(doc, min_k=1)}
    assert surfaces.get("Acme Corp") == 1
    assert surfaces.get("Acme") == 2


def test_clusters_are_ordered_most_mentions_first():
    ks = [c.k for c in find_mentions(DOC, min_k=1)]
    assert ks == sorted(ks, reverse=True)


def test_min_k_and_max_k_filter():
    assert all(c.k >= 3 for c in find_mentions(DOC, min_k=3))
    assert all(c.k <= 3 for c in find_mentions(DOC, min_k=1, max_k=3))


def test_linker_is_recorded():
    assert cluster("Acme").linker == "heuristic"


def test_spacy_request_falls_back_silently_when_absent():
    """Record which linker ran when spaCy was requested."""
    got = find_mentions(DOC, min_k=2, use_spacy=True)
    assert got and got[0].linker in ("spacy", "heuristic")


def test_geometry_is_measured_on_mentions():
    c = cluster("Acme")
    assert c.geometry.k == 4
    assert c.geometry.regime in ("near", "mid", "far")
    assert c.geometry.span_lens == [4, 4, 4, 4]


def test_mentions_are_sorted_and_point_at_real_text():
    c = cluster("Acme")
    starts = [m.start for m in c.mentions]
    assert starts == sorted(starts)
    for m in c.mentions:
        assert DOC[m.start : m.end] == "Acme"


def test_pick_rename_avoids_text_already_in_the_document():
    c = cluster("Acme")
    for seed in range(len(_RENAME_POOL) + 3):
        new = pick_rename(c, DOC, seed)
        assert new not in DOC and new != c.surface


def test_pick_rename_is_deterministic():
    c = cluster("Acme")
    assert pick_rename(c, DOC, 4) == pick_rename(c, DOC, 4)


def test_dc_a_uses_the_shared_instance_schema():
    inst = carve_dc_a(DOC, cluster("Acme"), seed=0, source_tag="acme_memo")
    assert isinstance(inst, Instance)
    assert inst.task == "DC_a_entity_consistency"
    assert inst.target_spans is None, "infilling tracks have no protected region"


def test_dc_a_holes_match_mentions_and_refill_exactly():
    c = cluster("Acme")
    inst = carve_dc_a(DOC, c, seed=0, source_tag="acme_memo")
    assert len(inst.holes) == c.k == 4
    assert substitute(inst.template, {h["id"]: "Acme" for h in inst.holes}) == DOC


def test_dc_a_holds_the_mask_budget_constant():
    inst = carve_dc_a(DOC, cluster("Acme"), seed=0, source_tag="acme_memo")
    assert inst.meta["masked_tokens_total"] == MASK_BUDGET
    assert render_canvas(inst.template, inst.holes, "[M]").count("[M]") == MASK_BUDGET


def test_dc_a_is_name_agnostic_but_requires_entity_form():
    inst = carve_dc_a(DOC, cluster("Acme"), seed=0, source_tag="acme_memo")
    types = {c["type"] for c in inst.constraints}
    assert types == {"equal", "regex"}
    ids = [h["id"] for h in inst.holes]
    assert verify(inst, {i: "Brightline" for i in ids}).ok
    assert not verify(inst, {i: "lowercase" for i in ids}).ok  # not entity-like
    bad = dict.fromkeys(ids, "Brightline")
    bad[ids[0]] = "Other"
    assert not verify(inst, bad).ok  # inconsistent


def test_dc_a_id_matches_meta():
    inst = carve_dc_a(DOC, cluster("Acme"), seed=0, source_tag="acme_memo")
    tid = parse_task_id(inst.id)
    assert tid.family == "DC-a" and tid.regime == inst.meta["regime"]
    assert tid.k is None


def test_dc_a_records_nuisance_variables():
    inst = carve_dc_a(DOC, cluster("Acme"), seed=0, source_tag="acme_memo")
    for key in (
        "k",
        "masked_tokens_total",
        "span_lens",
        "distances",
        "topology",
        "regime",
        "linker",
        "doc_chars",
        "doc_tokens",
    ):
        assert key in inst.meta
    assert inst.meta["topology"] == "star"


def test_dc_b_carries_target_spans_for_ucr():
    c = cluster("Acme")
    inst = carve_dc_b(DOC, c, seed=0, source_tag="acme_memo")
    assert inst.target_spans == [list(s) for s in c.spans]
    assert inst.holes == [], "DC-b is an edit task, not an infilling task"
    assert inst.template == DOC, "the model sees the document verbatim"
    for s, e in inst.target_spans:
        assert DOC[s:e] == "Acme"


def test_dc_b_records_the_ucr_denominator():
    inst = carve_dc_b(DOC, cluster("Acme"), seed=0, source_tag="acme_memo")
    assert inst.meta["n_outside_tokens"] > 0
    assert inst.meta["masked_tokens_total"] == 0


def test_dc_b_surgical_edit_passes():
    inst = carve_dc_b(DOC, cluster("Acme"), seed=0, source_tag="acme_memo")
    new = inst.verify["rename_to"]
    assert verify(inst, DOC.replace("Acme", new)).ok


def test_dc_b_collateral_damage_is_measured_but_does_not_fail_the_task():
    """The default limit measures changes without rejecting the answer for them."""
    inst = carve_dc_b(DOC, cluster("Acme"), seed=0, source_tag="acme_memo")
    new = inst.verify["rename_to"]
    edited = DOC.replace("Acme", new).replace("Friday", "Monday")
    r = verify(inst, edited)
    assert r.ok, r.reasons
    assert r.details["ucr"] > 0, "the damage must still be measured"
    assert "Friday" in r.details["changed_outside_tokens"]


def test_dc_b_can_still_gate_on_ucr_when_asked():
    """A zero change limit rejects a changed word outside the targets."""
    inst = carve_dc_b(DOC, cluster("Acme"), seed=0, source_tag="acme_memo", ucr_max=0.0)
    new = inst.verify["rename_to"]
    edited = DOC.replace("Acme", new).replace("Friday", "Monday")
    r = verify(inst, edited)
    assert not r.ok
    assert any("UCR" in reason for reason in r.reasons)


def test_dc_b_a_surgical_edit_scores_zero_ucr():
    inst = carve_dc_b(DOC, cluster("Acme"), seed=0, source_tag="acme_memo")
    r = verify(inst, DOC.replace("Acme", inst.verify["rename_to"]))
    assert r.ok and r.details["ucr"] == 0.0


def test_dc_b_incomplete_rename_fails():
    inst = carve_dc_b(DOC, cluster("Acme"), seed=0, source_tag="acme_memo")
    new = inst.verify["rename_to"]
    r = verify(inst, DOC.replace("Acme", new, 2))
    assert not r.ok
    assert any("still remain" in reason for reason in r.reasons)


def test_dc_b_doing_nothing_fails():
    inst = carve_dc_b(DOC, cluster("Acme"), seed=0, source_tag="acme_memo")
    assert not verify(inst, DOC).ok


def test_dc_b_rejects_a_fill_mapping():
    inst = carve_dc_b(DOC, cluster("Acme"), seed=0, source_tag="acme_memo")
    r = verify(inst, {0: "Brightline"})
    assert not r.ok and "full edited document" in r.reasons[0]


def test_dc_b_id_family():
    inst = carve_dc_b(DOC, cluster("Acme"), seed=0, source_tag="acme_memo")
    assert parse_task_id(inst.id).family == "DC-b"


def test_build_instances_pairs_dc_a_and_dc_b_on_identical_geometry():
    insts = build_instances(DOC, source_tag="acme_memo", per_stratum=3)
    by_family = {}
    for i in insts:
        by_family.setdefault(parse_task_id(i.id).family, []).append(i)
    assert by_family["DC-b"], "DC-b must always be buildable"
    for a in by_family.get("DC-a", []):
        mate = [
            b for b in by_family["DC-b"] if b.meta["gold_surface"] == a.meta["gold_surface"]
        ]
        assert mate, "every DC-a row should have a DC-b partner"
        assert mate[0].meta["distances"] == a.meta["distances"]
        assert mate[0].meta["k"] == a.meta["k"]


def test_build_instances_skips_dc_a_for_indivisible_k_but_keeps_dc_b():
    """Three mentions cannot share the eight-slot budget equally."""
    insts = build_instances(DOC, source_tag="acme_memo", per_stratum=5)
    for i in insts:
        fam = parse_task_id(i.id).family
        if fam == "DC-a":
            assert i.meta["masked_tokens_total"] == MASK_BUDGET
            assert MASK_BUDGET % i.meta["k"] == 0
    k3 = [i for i in insts if i.meta["k"] == 3]
    assert k3, "the k=3 clusters should still produce DC-b rows"
    assert all(parse_task_id(i.id).family == "DC-b" for i in k3)


def test_build_instances_ids_are_unique():
    insts = build_instances(DOC, source_tag="acme_memo", per_stratum=5)
    assert len({i.id for i in insts}) == len(insts)


def test_dc_a_accepts_a_per_hole_policy_for_odd_k():
    inst = carve_dc_a(
        DOC,
        cluster("Rivera"),
        seed=0,
        source_tag="acme_memo",
        policy=MaskPolicy(mode="constant_per_hole", per_hole=2),
    )
    assert inst.meta["k"] == 3 and inst.meta["masked_tokens_total"] == 6


# The surname occurs twice alone and once inside a longer name.
_NESTED = (
    "Ada Lovelace was a mathematician. Lovelace worked with Babbage.\n"
    "Later, Lovelace wrote the first algorithm.\n"
)


def test_count_surface_counts_nested_occurrences():
    from spanbench.verifiers.locality import count_surface

    assert count_surface(_NESTED, "Lovelace") == 3


def test_dc_b_refuses_a_cluster_that_misses_nested_occurrences():
    from spanbench.generation.carve_prose import carve_dc_b, find_mentions

    bare = [c for c in find_mentions(_NESTED, min_k=1) if c.surface == "Lovelace"]
    assert bare, "expected a bare-surname cluster"
    cluster = bare[0]
    assert cluster.k < 3, "the cluster should not see the nested mention"
    with pytest.raises(ValueError, match="word-boundary occurrence"):
        carve_dc_b(_NESTED, cluster, seed=0, source_tag="nested")


def test_build_instances_skips_the_ill_posed_dc_b_but_keeps_dc_a():
    """Infilling only checks the marked gaps."""
    from spanbench.generation.carve_prose import build_instances

    got = build_instances(_NESTED, source_tag="nested", min_k=2)
    kinds = {i.verify["kind"] for i in got}
    assert "locality" not in kinds or all(
        i.meta["k"] == count_ok(i) for i in got if i.verify["kind"] == "locality"
    )


def count_ok(inst):
    from spanbench.verifiers.locality import count_surface

    return count_surface(inst.template, inst.verify["original_surface"])


def test_every_built_dc_b_is_solvable_by_its_own_gold_answer():
    """The constructed reference must pass the verifier."""
    from spanbench.generation.carve_prose import build_instances
    from spanbench.verifiers import verify

    docs = [_NESTED, "Acme shipped Q3. Acme hired Rivera, and Rivera thanked Acme.\n"]
    for doc in docs:
        for inst in build_instances(doc, source_tag="t", min_k=2):
            if inst.verify["kind"] != "locality":
                continue
            edited = doc
            for s, e in sorted((tuple(x) for x in inst.target_spans), reverse=True):
                edited = edited[:s] + inst.verify["rename_to"] + edited[e:]
            res = verify(inst, edited)
            assert res.ok, f"{inst.id} unsolvable: {res.reasons}"


def test_dc_a_refuses_a_surface_its_own_constraint_would_reject():
    """Python treats 67P as uppercase, but the verifier requires an initial letter."""
    from spanbench.generation.carve_prose import carve_dc_a, find_mentions

    doc = (
        "The 67P comet was studied by Rosetta. 67P is a comet, and 67P was mapped in detail.\n"
    )
    cl = [c for c in find_mentions(doc, min_k=2) if c.surface == "67P"]
    assert cl, "the linker is expected to detect 67P"
    with pytest.raises(ValueError, match="does not match the entity constraint"):
        carve_dc_a(doc, cl[0], seed=0, source_tag="comet")


def test_every_built_dc_a_is_solvable_by_its_own_gold_answer():
    from spanbench.generation.carve_prose import build_instances
    from spanbench.verifiers import verify

    docs = [
        "The 67P comet was studied by Rosetta. 67P is a comet, and 67P was mapped.\n",
        "Acme shipped Q3. Acme hired Rivera, and Rivera thanked Acme.\n",
    ]
    for doc in docs:
        for inst in build_instances(doc, source_tag="t", min_k=2):
            if inst.verify["kind"] != "prose_consistency":
                continue
            gold = inst.meta["gold_surface"]
            res = verify(inst, {str(h["id"]): gold for h in inst.holes})
            assert res.ok, f"{inst.id} unsolvable: {res.reasons}"
