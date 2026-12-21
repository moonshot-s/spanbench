"""Test grouping, confidence intervals, missing observations and plot labels."""

import json

import pytest

from spanbench.report import (
    Cell,
    _log_ticks,
    _op_point,
    _op_point_from_label,
    _op_sort,
    aggregate_fig1,
    aggregate_locality,
    aggregate_pareto,
    build_report,
    coverage_table,
    load_rows,
    locality_table,
    model_budget_table,
    to_csv,
    to_latex,
    to_markdown,
    wilson,
)
from spanbench.taskids import make_task_id


def row(k, regime, ok, *, model="m", runner="ar_repair", nfe=10, cap=64, first=1):
    return {
        "instance_id": make_task_id("CC", slug="s", index=0, k=k, regime=regime),
        "model": model,
        "runner": runner,
        "success": ok,
        "nfe": nfe,
        "wall_time_s": 0.5,
        "n_rounds": 1,
        "first_success_round": first if ok else None,
        "cell": {
            "task": "CC_ident_consistency",
            "k": k,
            "regime": regime,
            "topology": "star",
            "masked_tokens_total": 8,
            "family": "CC",
        },
        "budget": {"max_nfe": cap, "max_rounds": 4},
    }


def dcb_row(
    *,
    ok,
    ucr,
    R=4,
    model="m",
    runner="ar_repair",
    regime="near",
    nfe=10,
    constrained=False,
    index=0,
):
    """Create a rename result with the change rate stored in the verifier details."""
    op = {"R": R}
    if constrained:
        op["interface_constrained"] = True
    return {
        "instance_id": make_task_id("DC-b", slug="s", index=index, regime=regime),
        "model": model,
        "runner": runner,
        "success": ok,
        "nfe": nfe,
        "wall_time_s": 0.5,
        "n_rounds": 1,
        "first_success_round": 1 if ok else None,
        "cell": {"task": "DC_b_entity_edit", "k": 3, "regime": regime, "family": "DC-b"},
        "budget": {"max_nfe": 64, "max_rounds": R},
        "details": {"verify": {"ucr": ucr, "n_outside": 100}, "op_point": op},
    }


def test_wilson_is_bounded_and_brackets_the_point():
    for n_ok, n in [(0, 10), (10, 10), (1, 3), (7, 9), (50, 100)]:
        p, lo, hi = wilson(n_ok, n)
        assert 0.0 <= lo <= hi <= 1.0
        assert lo <= p <= hi, "the interval must contain the point estimate"


def test_wilson_does_not_run_past_zero_or_one():
    """Check the Wilson interval at a boundary."""
    _, lo, _ = wilson(0, 8)
    assert lo == 0.0
    _, _, hi = wilson(8, 8)
    assert hi == 1.0


def test_wilson_narrows_with_n():
    _, lo_small, hi_small = wilson(5, 10)
    _, lo_big, hi_big = wilson(500, 1000)
    assert (hi_big - lo_big) < (hi_small - lo_small)


def test_wilson_empty_is_zero():
    assert wilson(0, 0) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("n", range(1, 40))
def test_wilson_error_bar_lengths_are_never_negative(n):
    """Error bars need nonnegative distances from the estimate to both limits."""
    for n_ok in (0, n):
        p, lo, hi = wilson(n_ok, n)
        assert p - lo >= 0.0, f"lo above p at n_ok={n_ok}, n={n}"
        assert hi - p >= 0.0, f"hi below p at n_ok={n_ok}, n={n}"


def test_cell_tracks_success_at_1_separately():
    c = Cell()
    c.add(row(2, "near", True, first=1))
    c.add(row(2, "near", True, first=3))
    c.add(row(2, "near", False))
    assert c.n == 3 and c.n_ok == 2
    assert c.rate == pytest.approx(2 / 3)
    assert c.rate_at1 == pytest.approx(1 / 3), "success@N must not be reported as success@1"


def test_empty_cell_is_safe():
    c = Cell()
    assert c.rate == 0.0 and c.mean_nfe == 0.0 and c.mean_rounds == 0.0


def test_fig1_groups_by_k_and_regime():
    rows = [row(2, "near", True), row(2, "near", False), row(4, "far", True)]
    agg = aggregate_fig1(rows)
    assert set(agg) == {(2, "near"), (4, "far")}
    assert agg[(2, "near")].n == 2 and agg[(2, "near")].rate == 0.5


def test_fig1_absent_cells_are_missing_not_zero():
    """A missing group has no measured success rate."""
    agg = aggregate_fig1([row(1, "near", True)])
    assert (1, "mid") not in agg and (1, "far") not in agg


def test_fig1_ignores_other_families():
    rows = [row(2, "near", True)]
    rows.append(
        {
            **row(2, "near", False),
            "instance_id": make_task_id("DC-a", slug="s", index=0, regime="near"),
            "cell": {"k": 2, "regime": "near", "family": "DC-a"},
        }
    )
    assert aggregate_fig1(rows, "CC")[(2, "near")].n == 1
    assert aggregate_fig1(rows, "DC-a")[(2, "near")].n == 1


def test_pareto_groups_by_label_then_budget():
    rows = [
        row(2, "near", True, cap=16),
        row(2, "near", False, cap=64),
        row(2, "near", True, cap=64, model="other"),
    ]
    agg = aggregate_pareto(rows)
    assert set(agg) == {"m / ar_repair", "other / ar_repair"}
    assert set(agg["m / ar_repair"]) == {16, 64}


def test_model_budget_table_columns_and_order():
    rows = [row(2, "near", True, cap=64), row(2, "near", False, cap=16)]
    table = model_budget_table(rows)
    assert [r["max_nfe"] for r in table] == [16, 64], "must sort by budget"
    for key in (
        "model_runner",
        "n",
        "success@1",
        "success@N",
        "ci_lo",
        "ci_hi",
        "mean_nfe",
        "mean_rounds",
        "mean_wall_s",
    ):
        assert key in table[0]


def test_uncapped_budget_is_labelled_and_sorts_last():
    rows = [row(2, "near", True, cap=None), row(2, "near", True, cap=16)]
    table = model_budget_table(rows)
    assert [r["max_nfe"] for r in table] == [16, "uncapped"]


def test_ucr_is_read_from_the_verifier_details():
    c = Cell()
    c.add(dcb_row(ok=True, ucr=0.10))
    c.add(dcb_row(ok=True, ucr=0.20))
    assert c.has_ucr and c.n_ucr_ok == 2
    assert c.ucr_given_success == pytest.approx(0.15)


def test_ucr_given_success_ignores_failures():
    """Failed attempts do not enter the average change rate among successes."""
    c = Cell()
    c.add(dcb_row(ok=True, ucr=0.40))
    c.add(dcb_row(ok=False, ucr=0.00))
    assert c.ucr_given_success == pytest.approx(0.40)
    assert len(c.ucr_all) == 2, "the unconditional list still sees both"


def test_ucr_is_none_not_zero_when_nothing_succeeded():
    """A group with no successes has no conditional change rate."""
    c = Cell()
    c.add(dcb_row(ok=False, ucr=0.9))
    assert c.ucr_given_success is None
    assert c.median_ucr_given_success is None


def test_cells_without_ucr_report_none_rather_than_zero():
    c = Cell()
    c.add(row(2, "near", True))  # CC: no target_spans, no UCR
    assert not c.has_ucr and c.ucr_given_success is None


def test_aggregate_locality_drops_rows_that_have_no_ucr():
    """Infilling defines no region for measuring unintended changes."""
    rows = [dcb_row(ok=True, ucr=0.2), row(2, "near", True)]
    agg = aggregate_locality(rows)
    assert set(agg) == {"m / ar_repair"}
    assert sum(c.n for c in agg["m / ar_repair"].values()) == 1


def test_aggregate_locality_splits_by_operating_point():
    rows = [dcb_row(ok=True, ucr=0.1, R=1), dcb_row(ok=True, ucr=0.3, R=4)]
    agg = aggregate_locality(rows)
    assert set(agg["m / ar_repair"]) == {"R=1", "R=4"}


def test_locality_table_always_pairs_ucr_with_success():
    """Each row with a change rate also needs a success rate."""
    table = locality_table([dcb_row(ok=True, ucr=0.2), dcb_row(ok=False, ucr=0.5)])
    assert len(table) == 1
    r = table[0]
    assert "ucr|success" in r and "success@N" in r
    assert r["n"] == 2 and r["n_success"] == 1
    assert r["ucr|success"] == pytest.approx(0.2)


def test_locality_table_marks_the_interface_constrained_point():
    """Mark zero change rates guaranteed by the editor."""
    table = locality_table(
        [
            dcb_row(ok=True, ucr=0.0, R=1, constrained=True),
            dcb_row(ok=True, ucr=0.2, R=4),
        ]
    )
    by_op = {r["op_point"]: r for r in table}
    assert by_op["R=1"]["interface_constrained"] is True
    assert by_op["R=4"]["interface_constrained"] is False


def test_locality_table_reports_na_when_no_instance_succeeded():
    table = locality_table([dcb_row(ok=False, ucr=0.7)])
    assert table[0]["ucr|success"] == "n/a"
    assert table[0]["n_success"] == 0


def test_op_sort_orders_knobs_numerically():
    """'R=10' must not sort between 'R=1' and 'R=2'."""
    labels = ["R=1", "R=2", "R=10"]
    assert sorted(labels, key=lambda s: _op_sort(_op_point_from_label(s))) == labels


def test_op_point_falls_back_to_budget_for_older_logs():
    r = dcb_row(ok=True, ucr=0.1, R=2)
    del r["details"]["op_point"]
    assert _op_point(r) == {"R": 2, "nfe_cap": 64}


def test_coverage_table_shows_zeros_explicitly():
    cov = coverage_table([row(1, "near", True), row(2, "far", True)])
    by_k = {r["k"]: r for r in cov}
    assert by_k[1]["near"] == 1 and by_k[1]["mid"] == 0 and by_k[1]["far"] == 0
    assert by_k[2]["far"] == 1


def test_load_rows_recovers_the_cell_from_the_id(tmp_path):
    p = tmp_path / "r.jsonl"
    bare = {
        "instance_id": "CC-k4-far-s-000",
        "model": "m",
        "runner": "r",
        "success": True,
        "nfe": 3,
        "wall_time_s": 0.1,
        "n_rounds": 1,
        "first_success_round": 1,
    }
    p.write_text(json.dumps(bare) + "\n")
    rows = load_rows([p])
    assert rows[0]["cell"]["k"] == 4 and rows[0]["cell"]["regime"] == "far"
    assert rows[0]["_run"] == "r"


def test_load_rows_skips_unparseable_lines(tmp_path, capsys):
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps(row(2, "near", True)) + "\n{ truncated\n\n")
    assert len(load_rows([p])) == 1
    assert "unparseable" in capsys.readouterr().err


def test_load_rows_merges_multiple_logs(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text(json.dumps(row(2, "near", True)) + "\n")
    b.write_text(json.dumps(row(4, "far", False)) + "\n")
    rows = load_rows([a, b])
    assert {r["_run"] for r in rows} == {"a", "b"}


def test_log_ticks_are_round_and_few():
    ticks = _log_ticks(14, 96)
    assert ticks and len(ticks) <= 6
    assert all(t > 0 and (t & (t - 1)) == 0 for t in ticks), "powers of two"
    assert ticks == sorted(ticks)


def test_log_ticks_handles_degenerate_input():
    assert _log_ticks(0, 10) == []
    assert _log_ticks(-5, -1) == []
    assert _log_ticks(32, 32)


def test_markdown_has_a_header_and_a_row_per_entry():
    md = to_markdown([{"a": 1, "b": 2}, {"a": 3, "b": 4}], "T")
    assert "### T" in md and md.count("\n|") >= 3


def test_markdown_empty_is_graceful():
    assert "no rows" in to_markdown([], "T")


def test_latex_escapes_underscores():
    tex = to_latex([{"model_runner": "a_b", "n": 1}], caption="c", label="l")
    assert r"model\_runner" in tex and r"a\_b" in tex
    assert r"\begin{table}" in tex and r"\label{l}" in tex


def test_csv_roundtrip(tmp_path):
    import csv

    p = tmp_path / "t.csv"
    to_csv([{"a": 1, "b": "x"}], p)
    assert list(csv.DictReader(open(p))) == [{"a": "1", "b": "x"}]


def test_build_report_writes_tables_and_figures(tmp_path):
    log = tmp_path / "res.jsonl"
    rows = []
    for k in (1, 2, 4, 8):
        for regime in ("near",) if k == 1 else ("near", "mid", "far"):
            for i in range(6):
                rows.append(row(k, regime, i % 2 == 0, nfe=10 * k))
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    out = tmp_path / "rep"
    summary = build_report([str(log)], out, mode="light")
    assert summary["n_rows"] == len(rows)
    for name in ("model_budget.csv", "fig1_cells.csv", "coverage.csv", "report.md"):
        assert (out / name).exists()
    # Skip the locality CSV when there are no renames.
    assert not (out / "locality.csv").exists()
    # Only check the plots if Matplotlib is installed.
    pytest.importorskip("matplotlib")
    assert (out / "fig1_success_vs_k_light.png").exists()
    assert (out / "fig_compute_pareto_light.png").exists()
    # Infilling alone produces no locality plot.
    assert summary["fig2"] is None
    assert not (out / "fig2_locality_pareto_light.png").exists()


def test_build_report_draws_fig2_when_editing_rows_are_present(tmp_path):
    log = tmp_path / "res.jsonl"
    rows = []
    for R, ucr, p_ok in ((1, 0.01, 0.4), (2, 0.05, 0.7), (4, 0.12, 0.9)):
        for i in range(10):
            rows.append(dcb_row(ok=i < int(p_ok * 10), ucr=ucr, R=R))
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    out = tmp_path / "rep"
    summary = build_report([str(log)], out, mode="light")
    assert (out / "locality.csv").exists()
    pytest.importorskip("matplotlib")
    assert (out / "fig2_locality_pareto_light.png").exists()
    assert summary["fig2"] is not None


def test_build_report_survives_an_empty_log(tmp_path):
    log = tmp_path / "empty.jsonl"
    log.write_text("")
    summary = build_report([str(log)], tmp_path / "rep2", mode="light")
    assert summary["n_rows"] == 0 and summary["fig1"] is None
