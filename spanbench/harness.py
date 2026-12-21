"""Run SpanBench tasks and write one JSON record per result.

A run can use a per-instance forward-pass limit and a total limit. On resume,
check the saved configuration and count previous work against the total.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from spanbench.generation.schema import Instance, read_jsonl, substitute
from spanbench.runners import BudgetMeter, build_runner
from spanbench.runners.models import ScriptedInfiller, ScriptedModel

SCHEMA_VERSION = 1

# Config keys that must match to allow a resume.
_IDENTITY_KEYS = (
    "instances",
    "runner",
    "model",
    "max_nfe",
    "max_rounds",
    "per_cell",
    "subset_seed",
    "shard",
    "only_kind",
    "schema_version",
)


def gold_response(instance: Instance):
    """Format the reference answer from the full record. Public records omit it."""
    if instance.verify.get("kind") == "locality":
        _ = instance.verify["original_surface"]  # Require both names on a rename task.
        new = instance.verify["rename_to"]
        # Replace targets from right to left to preserve the remaining offsets.
        doc = instance.template
        for s, e in sorted((tuple(x) for x in instance.target_spans or []), reverse=True):
            doc = doc[:s] + new + doc[e:]
        return doc
    # Signatures and calls have separate answers for each gap.
    per_hole = instance.meta.get("gold_fills")
    if per_hole:
        return json.dumps({str(h["id"]): per_hole[str(h["id"])] for h in instance.holes})

    gold = instance.meta.get("gold_name") or instance.meta.get("gold_surface")
    if gold is None:
        raise KeyError(
            f"{instance.id}: no gold key in meta; oracle needs un-stripped instances"
        )
    return json.dumps({str(h["id"]): gold for h in instance.holes})


def gold_full_text(instance) -> str:
    """Return the full reference document expected from a diffusion sampler."""
    if instance.verify.get("kind") == "locality":
        return gold_response(instance)  # already the full edited doc

    per_hole = instance.meta.get("gold_fills")
    if per_hole:
        fills = {int(k): v for k, v in per_hole.items()}
    else:
        gold = instance.meta.get("gold_name") or instance.meta.get("gold_surface")
        if gold is None:
            raise KeyError(
                f"{instance.id}: no gold key in meta; oracle needs un-stripped instances"
            )
        fills = {int(h["id"]): gold for h in instance.holes}
    return substitute(instance.template, fills)


def build_model_factory(spec: str, runner_name: str = ""):
    """Turn a CLI `--model` spec into a callable instance -> Model.

    Specs:
        oracle            reference answer as hole->fill JSON (no weights)
        oracle-dllm       reference answer as a full document (no weights)
        scripted:<text>   the same canned reply for every instance
        hf:<model_id>     autoregressive baseline, raw completion prompt
        chat:<model_id>   same, wrapped in the chat template (instruct models)
        dream:<model_id>  fixed-canvas infilling via the checkpoint's own code
        dllm:<model_id>   masked-diffusion infilling via the dllm library
        dllm-prompt:<id>  diffusion driven by prompting (fallback path)
        dreamon:<id>      variable-length infilling; k=1 instances only
    """
    if spec == "oracle":
        # The patch runner expects one replacement per target.
        if runner_name == "ar_patch":

            def _gold(inst):
                if inst.verify.get("kind") == "locality":
                    new = inst.verify["rename_to"]
                    return json.dumps(
                        {str(i): new for i in range(len(inst.target_spans or []))}
                    )
                return gold_response(inst)

            return lambda inst: ScriptedModel([_gold(inst)], name="oracle")
        return lambda inst: ScriptedModel([gold_response(inst)], name="oracle")

    if spec == "oracle-dllm":
        # The diffusion runner expects the entire document.
        return lambda inst: ScriptedInfiller([gold_full_text(inst)], name="oracle-dllm")

    if spec.startswith("scripted:"):
        payload = spec[len("scripted:") :]
        return lambda inst: ScriptedModel([payload], name="scripted")

    if spec.startswith("hf:"):
        from spanbench.runners.models import HFCausalLM

        model = HFCausalLM(spec[len("hf:") :])
        return lambda inst: model

    if spec.startswith("chat:"):
        # Use the checkpoint's chat template only when the caller requests it.
        from spanbench.runners.models import HFCausalLM

        model = HFCausalLM(spec[len("chat:") :], chat=True)
        return lambda inst: model

    if spec.startswith("dream:"):
        # Use the sampler supplied with this checkpoint.
        from spanbench.runners.models import DreamInfiller

        model = DreamInfiller(spec[len("dream:") :])
        return lambda inst: model

    if spec.startswith("dllm:"):
        from spanbench.runners.models import DllmInfiller

        model = DllmInfiller(spec[len("dllm:") :])
        return lambda inst: model

    if spec.startswith("dllm-prompt:"):
        # This adapter generates a response to a prompt with no gaps in the input.
        from spanbench.runners.models import DllmPrompted

        model = DllmPrompted(spec[len("dllm-prompt:") :])
        return lambda inst: model

    if spec.startswith("dreamon:"):
        from spanbench.runners.models import DreamOnInfiller

        model = DreamOnInfiller(spec[len("dreamon:") :])
        return lambda inst: model

    raise ValueError(
        f"unknown model spec {spec!r}; expected oracle | oracle-dllm | "
        f"scripted:<text> | hf:<id> | dream:<id> | dllm:<id> | dllm-prompt:<id> | "
        f"dreamon:<id>"
    )


def _family_of(task_id: str) -> str:
    from spanbench.taskids import parse_task_id

    try:
        return parse_task_id(task_id).family
    except Exception:
        return "?"


def cell_of(instance) -> tuple:
    """Return the same grouping key used by the dataset builder."""
    m = instance.meta
    return (
        _family_of(instance.id),
        m.get("view"),
        m.get("coord_type"),
        m.get("k"),
        m.get("regime"),
    )


def select_per_cell(instances, n: int, *, seed: int = 0):
    """Sample up to n instances per group with a fixed seed."""
    import collections
    import random

    order = list(instances)
    random.Random(seed).shuffle(order)
    counts: collections.Counter = collections.Counter()
    kept = []
    for inst in order:
        c = cell_of(inst)
        if counts[c] >= n:
            continue
        counts[c] += 1
        kept.append(inst)
    kept.sort(key=lambda i: i.id)
    return kept


def select_shard(instances, shard: str):
    """Assign every nth instance to worker i for a shard written as i/n."""
    try:
        i_s, n_s = shard.split("/")
        i, n = int(i_s), int(n_s)
    except ValueError:
        raise SystemExit(f"--shard must look like 0/4, got {shard!r}")
    if n < 1 or not (0 <= i < n):
        raise SystemExit(f"--shard {shard}: need 0 <= i < n and n >= 1")
    return [inst for j, inst in enumerate(instances) if j % n == i]


@dataclass
class ResultLog:
    """Append results to a JSON lines file and check the run settings on resume."""

    path: Path
    config: dict
    force: bool = False
    _fh: object = field(default=None, repr=False)
    done: set = field(default_factory=set)

    @property
    def manifest_path(self) -> Path:
        return self.path.with_suffix(self.path.suffix + ".manifest.json")

    def open(self) -> "ResultLog":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._check_manifest()
        self.done = self._read_done()
        self._fh = open(self.path, "a", encoding="utf-8")
        return self

    def _check_manifest(self) -> None:
        mp = self.manifest_path
        if mp.exists():
            old = json.loads(mp.read_text(encoding="utf-8"))
            diff = {
                k: (old.get(k), self.config.get(k))
                for k in _IDENTITY_KEYS
                if old.get(k) != self.config.get(k)
            }
            if diff and not self.force:
                raise SystemExit(
                    f"refusing to resume {self.path}: config differs from the "
                    f"existing run in {list(diff)} (was -> now: {diff}). Use a "
                    f"separate --out path. The --force flag allows mixed settings."
                )
        mp.write_text(json.dumps(self.config, indent=2, sort_keys=True), encoding="utf-8")

    def _read_done(self) -> set:
        if not self.path.exists():
            return set()
        done = set()
        with open(self.path, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(json.loads(line)["instance_id"])
                except (json.JSONDecodeError, KeyError):
                    # Retry the last instance if its log entry is incomplete.
                    print(
                        f"warning: {self.path}:{lineno} unparseable, will re-run",
                        file=sys.stderr,
                    )
        return done

    def append(self, row: dict) -> None:
        self._fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())  # Persist the result before starting the next instance.

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()


def run_sweep(
    instances: list[Instance],
    *,
    runner_name: str,
    model_factory,
    out_path: Path,
    max_nfe: int | None = None,
    max_rounds: int = 4,
    max_total_nfe: int | None = None,
    model_spec: str = "",
    instances_path: str = "",
    limit: int | None = None,
    per_cell: int | None = None,
    subset_seed: int = 0,
    shard: str | None = None,
    only_kind: str | None = None,
    force: bool = False,
    verbose: bool = True,
) -> dict:
    """Run `runner_name` over `instances`, appending results to `out_path`."""
    config = {
        "schema_version": SCHEMA_VERSION,
        "instances": instances_path or "<in-memory>",
        "n_instances": len(instances),
        "runner": runner_name,
        "model": model_spec,
        "max_nfe": max_nfe,
        "per_cell": per_cell,
        "subset_seed": subset_seed,
        "shard": shard,
        "only_kind": only_kind,
        "max_rounds": max_rounds,
        "max_total_nfe": max_total_nfe,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    todo = instances
    if only_kind:
        before = len(todo)
        todo = [i for i in todo if i.verify.get("kind") == only_kind]
        if verbose:
            print(f"only-kind {only_kind!r}: {len(todo)} of {before} instance(s)")
    if per_cell:
        todo = select_per_cell(todo, per_cell, seed=subset_seed)
        if verbose:
            n_cells = len({cell_of(i) for i in todo})
            print(
                f"subset: {len(todo)} instance(s) across {n_cells} cell(s), "
                f"at most {per_cell} per cell"
            )
    if limit:
        todo = todo[:limit]
    if shard:
        before = len(todo)
        todo = select_shard(todo, shard)
        if verbose:
            print(f"shard {shard}: {len(todo)} of {before} instance(s)")
    total_nfe = 0
    n_done = n_ok = n_skipped = 0
    t0 = time.perf_counter()

    with ResultLog(Path(out_path), config, force=force) as log:
        # Count forward passes from earlier runs toward the same limit.
        if log.done:
            total_nfe = _sum_prior_nfe(Path(out_path))
            if verbose:
                print(
                    f"resuming: {len(log.done)} instance(s) already done, "
                    f"{total_nfe} NFE already spent"
                )

        for inst in todo:
            if inst.id in log.done:
                n_skipped += 1
                continue

            if max_total_nfe is not None and total_nfe >= max_total_nfe:
                if verbose:
                    print(
                        f"stopping: sweep NFE cap {max_total_nfe} reached "
                        f"({total_nfe} spent); rerun to continue"
                    )
                break

            meter = BudgetMeter(max_nfe=max_nfe)
            t_inst = time.perf_counter()
            try:
                model = model_factory(inst)
                runner = build_runner(runner_name, model, max_rounds=max_rounds)
                result = runner.run(inst, meter)
                row = result.as_dict()
            except Exception as e:
                # Record the failed instance and continue the run.
                row = {
                    "instance_id": inst.id,
                    "runner": runner_name,
                    "model": model_spec,
                    "success": False,
                    "nfe": meter.nfe,
                    "wall_time_s": round(time.perf_counter() - t_inst, 4),
                    "n_rounds": 0,
                    "first_success_round": None,
                    "stopped_by": "error",
                    "final_reasons": [f"{type(e).__name__}: {e}"],
                    "rounds": [],
                    "details": {},
                }

            # Keep the grouping fields with the result.
            row["cell"] = {
                "task": inst.task,
                "family": _family_of(inst.id),
                "k": inst.meta.get("k"),
                "regime": inst.meta.get("regime"),
                "topology": inst.meta.get("topology"),
                "masked_tokens_total": inst.meta.get("masked_tokens_total"),
                "kind": inst.meta.get("kind"),
                # Separate mask rules and task types when aggregating results.
                "view": inst.meta.get("view"),
                "coord_type": inst.meta.get("coord_type"),
                "exact_total": inst.meta.get("exact_total"),
            }
            row["budget"] = {"max_nfe": max_nfe, "max_rounds": max_rounds}
            log.append(row)

            total_nfe += row["nfe"]
            n_done += 1
            n_ok += bool(row["success"])
            if verbose:
                mark = "ok " if row["success"] else "FAIL"
                print(
                    f"[{n_done}/{len(todo) - n_skipped}] {mark} {inst.id} "
                    f"nfe={row['nfe']} rounds={row['n_rounds']} "
                    f"{row['wall_time_s']:.2f}s"
                )

    summary = {
        "n_instances": len(todo),
        "n_run": n_done,
        "n_skipped_resumed": n_skipped,
        "n_success": n_ok,
        # The invocation has no success rate if every instance was already complete.
        "success_rate": (n_ok / n_done) if n_done else None,
        "total_nfe": total_nfe,
        "wall_time_s": round(time.perf_counter() - t0, 3),
        "out": str(out_path),
    }
    if verbose:
        print(json.dumps(summary, indent=2))
    return summary


def _sum_prior_nfe(path: Path) -> int:
    total = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                try:
                    total += int(json.loads(line).get("nfe", 0))
                except (json.JSONDecodeError, TypeError, ValueError):
                    pass
    return total


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m spanbench.harness",
        description="Run a SpanBench sweep (resumable, NFE-budgeted).",
    )
    p.add_argument("--instances", required=True, help="instances JSONL")
    p.add_argument("--out", required=True, help="results JSONL (appended; resumable)")
    p.add_argument("--runner", default="ar_repair")
    p.add_argument(
        "--model",
        default="oracle",
        help="oracle | oracle-dllm | scripted:<text> | hf:<id> | "
        "dream:<id> | dllm:<id> | dllm-prompt:<id> | "
        "dreamon:<id>",
    )
    p.add_argument("--max-nfe", type=int, default=None, help="per-instance forward-pass cap")
    p.add_argument("--max-rounds", type=int, default=4)
    p.add_argument(
        "--max-total-nfe",
        type=int,
        default=None,
        help="stop the sweep once cumulative NFE reaches this",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="hard cap on total instances, applied after --per-cell",
    )
    p.add_argument(
        "--per-cell",
        type=int,
        default=None,
        help="take at most N instances from each (family, view, "
        "coord_type, k, regime) cell. Use this for smoke runs: "
        "--limit alone samples one or two cells.",
    )
    p.add_argument("--subset-seed", type=int, default=0, help="seed for --per-cell sampling")
    p.add_argument(
        "--shard",
        default=None,
        metavar="I/N",
        help="run only worker I of N, taking every Nth instance. "
        "Use this to split a sweep across processes or "
        "machines; each worker writes its own file and "
        "report.py merges them.",
    )
    p.add_argument(
        "--only-kind",
        default=None,
        help="run only instances whose verify.kind matches "
        "(code | prose | locality). Filters the canonical "
        "instance file in place of a subset file, so the "
        "dataset hash on every row stays the published one.",
    )
    p.add_argument("--force", action="store_true", help="resume even if the run config differs")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    instances = read_jsonl(args.instances)
    if not instances:
        print(f"no instances in {args.instances}", file=sys.stderr)
        return 1

    summary = run_sweep(
        instances,
        runner_name=args.runner,
        model_factory=build_model_factory(args.model, runner_name=args.runner),
        out_path=Path(args.out),
        max_nfe=args.max_nfe,
        max_rounds=args.max_rounds,
        max_total_nfe=args.max_total_nfe,
        model_spec=args.model,
        instances_path=args.instances,
        limit=args.limit,
        per_cell=args.per_cell,
        subset_seed=args.subset_seed,
        shard=args.shard,
        only_kind=args.only_kind,
        force=args.force,
        verbose=not args.quiet,
    )
    return 0 if summary["n_run"] or summary["n_skipped_resumed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
