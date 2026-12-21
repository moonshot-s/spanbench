"""Record full rename responses and exact scores during a new run.

The original verifier still controls retries and feedback. Use a separate
output file for each process.
"""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
from common import instances
from exact import exact_edit, expected, exact_patch
from spanbench.harness import build_model_factory
from spanbench.runners import BudgetMeter, build_runner
from spanbench.runners import ar_repair, dllm_native, dllm_revise
from spanbench.verifiers import verify


def record(x, runner, cap=None):
    if not x.target_spans:
        raise ValueError("Only rename instances are supported")
    module = {
        "ar_repair": ar_repair,
        "ar_patch": ar_repair,
        "dllm_native": dllm_native,
        "dllm_revise": dllm_revise,
    }[runner.name]
    checked = []
    generated = []
    original = runner.model.generate

    def capture_generate(*args, **kwargs):
        answer = original(*args, **kwargs)
        generated.append(answer.text)
        return answer

    def capture_verify(inst, doc, **kwargs):
        result = verify(inst, doc, **kwargs)
        checked.append(doc)
        return result

    # Restrict the patch to this call. Each process writes its own log.
    with (
        patch.object(runner.model, "generate", capture_generate),
        patch.object(module, "verify", capture_verify),
    ):
        row = runner.run(x, BudgetMeter(max_nfe=cap)).as_dict()
    if len(row["rounds"]) != len(generated):
        raise RuntimeError("Generation and round logs diverged, check budget or adapter")
    documents = iter(checked)
    for a, raw in zip(row["rounds"], generated, strict=True):
        doc = next(documents) if a["parse_ok"] else None
        literal = exact_edit(x, doc)
        exact = literal
        if runner.name == "ar_repair" and doc is not None:
            exact = doc == expected(x).strip("\n")
        if runner.name == "ar_patch" and doc is not None:
            obj = ar_repair._first_json_object(ar_repair._strip_fence(raw))
            exact = literal and exact_patch(x, obj)
        a.update(raw_full=raw, document=doc, byte_exact=literal, exact=exact)
    assert next(documents, None) is None
    row.update(
        stopping_rule="original verifier",
        terminal_exact=bool(row["rounds"] and row["rounds"][-1]["exact"]),
        target_sha256=hashlib.sha256(expected(x).encode()).hexdigest(),
    )
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["dev", "held"], required=True)
    p.add_argument(
        "--runner",
        choices=[
            "ar_patch",
            "ar_repair",
            "dllm_targets",
            "dllm_native",
            "dllm_s3",
            "dllm_full",
            "dllm_revise",
        ],
        required=True,
    )
    p.add_argument("--model", required=True, help="A SpanBench model spec, e.g. oracle-dllm")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-nfe", type=int, default=None)
    args = p.parse_args()
    if args.model == "oracle" and args.runner not in ("ar_patch", "ar_repair"):
        p.error("Use oracle-dllm for diffusion")
    cases = [x for x in instances(args.split).values() if x.target_spans][: args.limit]
    factory = build_model_factory(args.model, args.runner)
    rounds = 4 if args.runner in ("ar_patch", "ar_repair", "dllm_revise") else 1
    with args.out.open("x", encoding="utf-8") as f:
        for x in cases:
            r = record(
                x, build_runner(args.runner, factory(x), max_rounds=rounds), args.max_nfe
            )
            r.update(
                split=args.split,
                protocol=args.runner,
                model_spec=args.model,
                max_rounds=rounds,
                max_nfe=args.max_nfe,
            )
            print(json.dumps(r, ensure_ascii=False), file=f, flush=True)


if __name__ == "__main__":
    main()
