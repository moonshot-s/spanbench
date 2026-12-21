"""Test valid task IDs and reject malformed components."""

import pytest

from spanbench.taskids import (
    REGIMES,
    VALID_K,
    TaskIdError,
    make_task_id,
    parse_task_id,
    slugify,
)


@pytest.mark.parametrize("k", VALID_K)
@pytest.mark.parametrize("regime", REGIMES)
def test_cc_roundtrip(k, regime):
    raw = make_task_id("CC", slug="running_total", index=7, k=k, regime=regime)
    assert raw == f"CC-k{k}-{regime}-running_total-007"
    tid = parse_task_id(raw)
    assert (tid.family, tid.k, tid.regime, tid.slug, tid.index) == (
        "CC",
        k,
        regime,
        "running_total",
        7,
    )
    assert tid.track == "code" and not tid.is_appendix


@pytest.mark.parametrize("family", ["DC-a", "DC-b"])
def test_dc_roundtrip(family):
    raw = make_task_id(family, slug="acme_memo", index=12, regime="mid")
    assert raw == f"{family}-mid-acme_memo-012"
    tid = parse_task_id(raw)
    assert tid.family == family and tid.regime == "mid" and tid.index == 12
    assert tid.k is None  # DC records k in meta, not in the id
    assert tid.track == "prose"


def test_ix_roundtrip():
    raw = make_task_id("IX", slug="acc", index=3, tag="partialmask")
    assert raw == "IX-partialmask-acc-003"
    tid = parse_task_id(raw)
    assert tid.family == "IX" and tid.tag == "partialmask" and tid.is_appendix
    assert tid.track == "appendix"


def test_index_zero_pads_and_grows():
    assert make_task_id("IX", slug="a", index=5, tag="t").endswith("-005")
    assert make_task_id("IX", slug="a", index=1234, tag="t").endswith("-1234")
    assert parse_task_id("IX-t-a-1234").index == 1234


def test_slug_is_normalized_not_rejected():
    assert (
        make_task_id("IX", slug="Running Total!", index=0, tag="t") == "IX-t-running_total-000"
    )


@pytest.mark.parametrize(
    "bad",
    [
        "CC-k3-near-a-000",  # k not in VALID_K
        "CC-k2-close-a-000",  # unknown regime
        "DC-c-near-a-000",  # unknown variant
        "CC-k2-near-a-1",  # index too short
        "cc-k2-near-a-000",  # wrong case
        "CC-near-a-000",  # missing k
        "",
        "garbage",
    ],
)
def test_unparseable_raises(bad):
    with pytest.raises(TaskIdError):
        parse_task_id(bad)


def test_make_rejects_bad_fields():
    with pytest.raises(TaskIdError):
        make_task_id("CC", slug="a", index=0, k=3, regime="near")  # bad k
    with pytest.raises(TaskIdError):
        make_task_id("CC", slug="a", index=0, k=2, regime="close")  # bad regime
    with pytest.raises(TaskIdError):
        make_task_id("CC", slug="a", index=0, regime="near")  # k missing
    with pytest.raises(TaskIdError):
        make_task_id("IX", slug="a", index=0)  # tag missing
    with pytest.raises(TaskIdError):
        make_task_id("ZZ", slug="a", index=0)  # bad family
    with pytest.raises(TaskIdError):
        make_task_id("CC", slug="a", index=-1, k=2, regime="near")  # negative


def test_slugify_rejects_empty():
    with pytest.raises(TaskIdError):
        slugify("!!!")
