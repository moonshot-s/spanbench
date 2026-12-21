"""Test run limits, resuming interrupted runs and per-instance logs."""

import json

import pytest

from spanbench.generation import carve_code as cc
from spanbench.generation import carve_prose as cp
from spanbench.generation.schema import read_jsonl, write_jsonl
from spanbench.harness import (
    ResultLog,
    build_model_factory,
    gold_response,
    main,
    run_sweep,
)

SRC = (
    "def running_total(nums):\n    acc = 0\n    out = []\n    for n in nums:\n"
    "        acc = acc + n\n        out.append(acc)\n    return out\n\n"
    "def twice(x):\n    return running_total(x) + running_total(x)\n"
)
TESTS = "assert running_total([1, 2]) == [1, 3]\nassert twice([1]) == [1, 1]"
DOC = (
    "Subject: Q3 planning for Acme\n\nDear Rivera,\n\nAcme has approved the Q3 "
    "budget. Please forward the Acme roadmap to Rivera before Friday so that the "
    "Q3 review can proceed. The NDA with Acme is already signed.\n\nThanks,\nMorgan\n"
)


@pytest.fixture
def corpus(tmp_path):
    insts = cc.build_instances(SRC, tests=TESTS, entry="twice", source_tag="running_total")
    insts += cp.build_instances(DOC, source_tag="acme_memo")
    path = tmp_path / "instances.jsonl"
    write_jsonl(path, insts)
    return path, insts


def test_oracle_solves_every_instance(corpus, tmp_path):
    """Reference answers must pass before evaluating model outputs."""
    path, insts = corpus
    out = tmp_path / "res.jsonl"
    s = run_sweep(
        read_jsonl(path),
        runner_name="ar_repair",
        model_factory=build_model_factory("oracle"),
        out_path=out,
        model_spec="oracle",
        instances_path=str(path),
        verbose=False,
    )
    assert s["n_run"] == len(insts)
    assert s["success_rate"] == 1.0, "oracle must score 1.0 on every track"


def test_gold_response_shapes():
    inst = cc.carve(SRC, "nums", tests=TESTS, entry="twice", seed=0, source_tag="s")
    fills = json.loads(gold_response(inst))
    assert set(fills) == {str(h["id"]) for h in inst.holes}
    assert set(fills.values()) == {"nums"}

    cl = [c for c in cp.find_mentions(DOC, min_k=2) if c.surface == "Acme"][0]
    dcb = cp.carve_dc_b(DOC, cl, seed=0, source_tag="s")
    edited = gold_response(dcb)
    assert dcb.verify["rename_to"] in edited and "Acme" not in edited


def test_gold_response_refuses_stripped_instances():
    inst = cc.carve(SRC, "nums", tests=TESTS, entry="twice", seed=0, source_tag="s")
    with pytest.raises(KeyError, match="gold"):
        gold_response(inst.public())


def test_every_row_logs_nfe_walltime_and_cell(corpus, tmp_path):
    path, _ = corpus
    out = tmp_path / "res.jsonl"
    run_sweep(
        read_jsonl(path),
        runner_name="ar_repair",
        model_factory=build_model_factory("oracle"),
        out_path=out,
        model_spec="oracle",
        verbose=False,
    )
    rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    assert rows
    for row in rows:
        assert row["nfe"] > 0 and row["wall_time_s"] >= 0
        assert set(row["cell"]) >= {"task", "k", "regime", "topology", "masked_tokens_total"}
        assert row["budget"]["max_rounds"] == 4


def test_failing_rows_still_log_spent_nfe(corpus, tmp_path):
    """Count forward passes used even on failure."""
    path, _ = corpus
    out = tmp_path / "res.jsonl"
    run_sweep(
        read_jsonl(path),
        runner_name="ar_repair",
        model_factory=build_model_factory('scripted:{"0": "zzz"}'),
        out_path=out,
        model_spec="scripted",
        max_nfe=500,
        verbose=False,
    )
    rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    assert rows and all(not r["success"] for r in rows)
    assert all(0 < r["nfe"] <= 500 for r in rows)
    assert all(r["stopped_by"] in ("rounds", "budget") for r in rows)


def test_model_factory_exception_becomes_an_error_row(corpus, tmp_path):
    path, _ = corpus
    out = tmp_path / "res.jsonl"

    def boom(_inst):
        raise RuntimeError("no weights")

    s = run_sweep(
        read_jsonl(path),
        runner_name="ar_repair",
        model_factory=boom,
        out_path=out,
        model_spec="boom",
        verbose=False,
    )
    rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    assert s["n_run"] == len(rows), "an error must still produce a row"
    assert all(r["stopped_by"] == "error" for r in rows)
    assert all("no weights" in r["final_reasons"][0] for r in rows)


def test_per_instance_cap_is_never_exceeded(corpus, tmp_path):
    path, _ = corpus
    out = tmp_path / "res.jsonl"
    run_sweep(
        read_jsonl(path),
        runner_name="ar_repair",
        model_factory=build_model_factory('scripted:{"0": "zzz"}'),
        out_path=out,
        model_spec="scripted",
        max_nfe=12,
        verbose=False,
    )
    rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    assert all(r["nfe"] <= 12 for r in rows)


def test_sweep_level_cap_stops_early(corpus, tmp_path):
    path, insts = corpus
    out = tmp_path / "res.jsonl"
    s = run_sweep(
        read_jsonl(path),
        runner_name="ar_repair",
        model_factory=build_model_factory("oracle"),
        out_path=out,
        model_spec="oracle",
        max_total_nfe=1,
        verbose=False,
    )
    assert s["n_run"] < len(insts), "the sweep cap must stop it short"


def test_resume_counts_prior_nfe_against_the_sweep_cap(corpus, tmp_path):
    """Include previous work when checking the limit."""
    path, _ = corpus
    out = tmp_path / "res.jsonl"
    first = run_sweep(
        read_jsonl(path),
        runner_name="ar_repair",
        model_factory=build_model_factory("oracle"),
        out_path=out,
        model_spec="oracle",
        limit=2,
        verbose=False,
    )
    second = run_sweep(
        read_jsonl(path),
        runner_name="ar_repair",
        model_factory=build_model_factory("oracle"),
        out_path=out,
        model_spec="oracle",
        verbose=False,
    )
    assert second["total_nfe"] > first["total_nfe"]
    assert second["n_skipped_resumed"] == 2


def test_resume_skips_completed_instances(corpus, tmp_path):
    path, insts = corpus
    out = tmp_path / "res.jsonl"
    run_sweep(
        read_jsonl(path),
        runner_name="ar_repair",
        model_factory=build_model_factory("oracle"),
        out_path=out,
        model_spec="oracle",
        limit=2,
        verbose=False,
    )
    assert len(out.read_text().strip().splitlines()) == 2

    s = run_sweep(
        read_jsonl(path),
        runner_name="ar_repair",
        model_factory=build_model_factory("oracle"),
        out_path=out,
        model_spec="oracle",
        verbose=False,
    )
    assert s["n_skipped_resumed"] == 2
    assert s["n_run"] == len(insts) - 2
    lines = out.read_text().strip().splitlines()
    assert len(lines) == len(insts)
    ids = [json.loads(line)["instance_id"] for line in lines]
    assert len(set(ids)) == len(ids), "resume must not duplicate rows"


def test_fully_resumed_run_reports_null_rate_not_zero(corpus, tmp_path):
    path, _ = corpus
    out = tmp_path / "res.jsonl"
    kw = dict(
        runner_name="ar_repair",
        model_factory=build_model_factory("oracle"),
        out_path=out,
        model_spec="oracle",
        verbose=False,
    )
    run_sweep(read_jsonl(path), **kw)
    again = run_sweep(read_jsonl(path), **kw)
    assert again["n_run"] == 0
    assert again["success_rate"] is None, "0.0 would read as 'everything failed'"


def test_config_mismatch_is_refused(corpus, tmp_path):
    path, _ = corpus
    out = tmp_path / "res.jsonl"
    run_sweep(
        read_jsonl(path),
        runner_name="ar_repair",
        model_factory=build_model_factory("oracle"),
        out_path=out,
        model_spec="oracle",
        limit=1,
        verbose=False,
    )
    with pytest.raises(SystemExit, match="refusing to resume"):
        run_sweep(
            read_jsonl(path),
            runner_name="ar_repair",
            model_factory=build_model_factory("oracle"),
            out_path=out,
            model_spec="a-different-model",
            verbose=False,
        )


def test_force_allows_a_mismatched_resume(corpus, tmp_path):
    path, _ = corpus
    out = tmp_path / "res.jsonl"
    run_sweep(
        read_jsonl(path),
        runner_name="ar_repair",
        model_factory=build_model_factory("oracle"),
        out_path=out,
        model_spec="oracle",
        limit=1,
        verbose=False,
    )
    s = run_sweep(
        read_jsonl(path),
        runner_name="ar_repair",
        model_factory=build_model_factory("oracle"),
        out_path=out,
        model_spec="other",
        force=True,
        verbose=False,
    )
    assert s["n_skipped_resumed"] == 1


def test_torn_final_line_is_tolerated(corpus, tmp_path):
    """Recover completed records if the final write was interrupted."""
    path, insts = corpus
    out = tmp_path / "res.jsonl"
    run_sweep(
        read_jsonl(path),
        runner_name="ar_repair",
        model_factory=build_model_factory("oracle"),
        out_path=out,
        model_spec="oracle",
        limit=2,
        verbose=False,
    )
    with open(out, "a") as fh:
        fh.write('{"instance_id": "TRUNCA')

    s = run_sweep(
        read_jsonl(path),
        runner_name="ar_repair",
        model_factory=build_model_factory("oracle"),
        out_path=out,
        model_spec="oracle",
        verbose=False,
    )
    assert s["n_skipped_resumed"] == 2 and s["n_run"] == len(insts) - 2


def test_manifest_is_written(corpus, tmp_path):
    path, _ = corpus
    out = tmp_path / "res.jsonl"
    run_sweep(
        read_jsonl(path),
        runner_name="ar_repair",
        model_factory=build_model_factory("oracle"),
        out_path=out,
        model_spec="oracle",
        limit=1,
        verbose=False,
    )
    manifest = json.loads((tmp_path / "res.jsonl.manifest.json").read_text())
    assert manifest["model"] == "oracle" and manifest["runner"] == "ar_repair"
    assert "started_at" in manifest and "schema_version" in manifest


def test_result_log_creates_missing_directories(tmp_path):
    out = tmp_path / "deep" / "nested" / "res.jsonl"
    with ResultLog(out, {"model": "m"}) as log:
        log.append({"instance_id": "x", "nfe": 1})
    assert out.exists() and log.done == set()


def test_unknown_model_spec_raises():
    with pytest.raises(ValueError, match="unknown model spec"):
        build_model_factory("unknown-model")


def test_scripted_spec_returns_its_payload():
    inst = cc.carve(SRC, "nums", tests=TESTS, entry="twice", seed=0, source_tag="s")
    model = build_model_factory('scripted:{"0": "aa"}')(inst)
    assert model.generate("p").text == '{"0": "aa"}'


def test_cli_end_to_end(corpus, tmp_path, capsys):
    path, insts = corpus
    out = tmp_path / "cli.jsonl"
    rc = main(
        [
            "--instances",
            str(path),
            "--out",
            str(out),
            "--model",
            "oracle",
            "--max-rounds",
            "2",
            "--quiet",
        ]
    )
    assert rc == 0
    assert len(out.read_text().strip().splitlines()) == len(insts)


def test_cli_rejects_empty_instance_file(tmp_path, capsys):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    assert main(["--instances", str(empty), "--out", str(tmp_path / "o.jsonl")]) == 1
