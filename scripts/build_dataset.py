"""Build the SpanBench development split and its datasheet.

Run python scripts/build_dataset.py --target 1200 from the package root.
The builder groups short Python programs into modules and runs their tests
before and after grouping. Use an isolated environment for corpus code.

In data/, instances.jsonl includes reference answers, instances.public.jsonl
omits the gold fields and DATASHEET.md records source and task counts.
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import random
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spanbench.generation import carve_prose
from spanbench.generation.carve_code import (
    COORD_SAME_VALUE,
    COORD_STRUCTURAL,
    VIEWS,
    build_instances as build_code_instances,
)
from spanbench.generation.corpora import (
    CodeDoc,
    estimate_tokens,
    filter_context_band,
    load_humaneval,
    load_mbpp,
    load_wikipedia_bios,
    runs_clean,
)
from spanbench.generation.schema import write_jsonl
from spanbench.taskids import REGIMES, VALID_K, parse_task_id

# Estimated tokens per input document.
BAND = (200, 350)

# Sample at most this many instances from each group.
PER_CELL_CAP = 150


def _toplevel_names(source: str) -> set[str]:
    """Top-level bindings, used to detect collisions between bundled programs."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
    return names


def _demote_docstring(source: str) -> str:
    """Keep the problem statement as comments when appending another program."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    doc = ast.get_docstring(tree)
    if not doc or not tree.body:
        return source
    end = tree.body[0].end_lineno or 1
    lines = source.splitlines()
    body = "\n".join(lines[end:]).lstrip("\n")
    commented = "\n".join(f"# {ln}" for ln in doc.strip().splitlines())
    return f"{commented}\n{body}"


@dataclass
class Bundle:
    tag: str
    source: str
    tests: str
    members: list[str]
    origins: list[str]

    @property
    def source_tokens(self) -> int:
        return estimate_tokens(self.source)


def make_bundles(
    docs: list[CodeDoc],
    *,
    band=BAND,
    timeout: float = 15.0,
    max_members: int = 4,
    verbose: bool = True,
) -> tuple[list[Bundle], dict]:
    """Group programs in source order until the estimated length reaches the target band.

    Start a new module if the next program would exceed the limit or reuse a
    name. Run the combined tests before keeping a module.
    """
    lo, hi = band
    stats = collections.Counter()
    bundles: list[Bundle] = []

    cur: list[CodeDoc] = []
    cur_names: set[str] = set()

    def flush() -> None:
        nonlocal cur, cur_names
        if not cur:
            return
        parts, tests = [], []
        for i, d in enumerate(cur):
            parts.append(d.source if i == 0 else _demote_docstring(d.source))
            tests.append(d.tests)
        source = "\n\n\n".join(parts).rstrip() + "\n"
        test_block = "\n".join(tests)
        ok, why = runs_clean(source, test_block, timeout=timeout)
        if not ok:
            stats["bundles_failed_gate"] += 1
            if verbose:
                print(f"  bundle {[d.tag for d in cur]} rejected: {why}", file=sys.stderr)
        else:
            bundles.append(
                Bundle(
                    tag=cur[0].tag,
                    source=source,
                    tests=test_block,
                    members=[d.origin_id for d in cur],
                    origins=sorted({d.origin for d in cur}),
                )
            )
            stats[f"bundles_of_{len(cur)}"] += 1
        cur, cur_names = [], set()

    for d in docs:
        names = _toplevel_names(d.source)
        # A repeated binding could change which function a test calls.
        if cur and (names & cur_names):
            stats["splits_on_name_collision"] += 1
            flush()
            names = _toplevel_names(d.source)
        projected = estimate_tokens("\n\n\n".join([x.source for x in cur] + [d.source]))
        if cur and (projected > hi or len(cur) >= max_members):
            flush()
        cur.append(d)
        cur_names |= names
        if estimate_tokens("\n\n\n".join(x.source for x in cur)) >= lo:
            flush()
    flush()
    return bundles, dict(stats)


def _cell_of(inst) -> tuple:
    """Group by task family, mask rule, coordination type, gap count and distance."""
    m = inst.meta
    return (
        parse_task_id(inst.id).family,
        m.get("view"),
        m.get("coord_type"),
        m.get("k"),
        m.get("regime"),
    )


def content_key(inst) -> tuple:
    """What makes two instances the same task, ignoring their ids."""
    return (
        inst.template,
        json.dumps(inst.holes, sort_keys=True),
        json.dumps(inst.target_spans),
        json.dumps(inst.verify, sort_keys=True),
    )


def dedupe(instances: list) -> tuple[list, int]:
    """Drop duplicate tasks even when their IDs differ.

    The two mask rules can produce identical inputs when parameter lists
    need more space than either rule assigns.
    """
    seen, kept, dropped = set(), [], 0
    for inst in instances:
        k = content_key(inst)
        if k in seen:
            dropped += 1
            continue
        seen.add(k)
        kept.append(inst)
    return kept, dropped


def balance(instances: list, *, per_cell: int = PER_CELL_CAP, seed: int = 0) -> list:
    """Shuffle with a fixed seed before limiting each group to avoid source-order bias."""
    rng = random.Random(seed)
    order = list(instances)
    rng.shuffle(order)
    counts: collections.Counter = collections.Counter()
    kept = []
    for inst in order:
        c = _cell_of(inst)
        if counts[c] >= per_cell:
            continue
        counts[c] += 1
        kept.append(inst)
    kept.sort(key=lambda i: i.id)
    return kept


def oracle_check(instances, *, timeout: float = 10.0) -> dict:
    """Check that the reference answers pass the same verifier used for model outputs."""
    from spanbench.harness import gold_response
    from spanbench.verifiers import verify

    failures = []
    for inst in instances:
        try:
            raw = gold_response(inst)
            parsed = json.loads(raw) if inst.holes else raw
            res = verify(inst, parsed, timeout=timeout)
            if not res.ok:
                failures.append((inst.id, (res.reasons or ["?"])[0][:200]))
                continue

            # A second valid name detects tests that require the original identifier.
            has_equal = any(c.get("type") == "equal" for c in inst.constraints)
            if has_equal and inst.verify.get("kind") == "code":
                probe = "spanbench_probe_name"
                while probe in inst.template or probe in inst.verify.get("tests", ""):
                    probe += "_x"
                res2 = verify(inst, {str(h["id"]): probe for h in inst.holes}, timeout=timeout)
                if not res2.ok:
                    failures.append(
                        (inst.id, "NOT NAME-AGNOSTIC: " + (res2.reasons or ["?"])[0][:180])
                    )
        except Exception as e:  # Report verifier errors as failures.
            failures.append((inst.id, f"{type(e).__name__}: {e}"))
    return {
        "n": len(instances),
        "n_solvable": len(instances) - len(failures),
        "failures": failures,
    }


def _md_table(rows: list[dict], cols: list[str]) -> str:
    if not rows:
        return "_(none)_\n"
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "-")) for c in cols) + " |")
    return "\n".join(out) + "\n"


def _dist(values: list[int]) -> str:
    if not values:
        return "n/a"
    v = sorted(values)
    return f"min {v[0]}, median {v[len(v) // 2]}, max {v[-1]}, mean {statistics.fmean(v):.0f}"


def datasheet(
    instances,
    *,
    code_stats,
    prose_stats,
    bundle_stats,
    band_report,
    bios,
    target,
    oracle: dict | None = None,
) -> str:
    by_family: collections.Counter = collections.Counter()
    for i in instances:
        by_family[i.id.split("-")[0] if not i.id.startswith("DC") else i.id[:4]] += 1

    grid = collections.Counter(_cell_of(i) for i in instances)
    cc_rows = []
    for (family, view, coord, k, regime), n in sorted(
        grid.items(),
        key=lambda t: (
            t[0][0],
            str(t[0][1]),
            str(t[0][2]),
            t[0][3] or 0,
            REGIMES.index(t[0][4]) if t[0][4] in REGIMES else 9,
        ),
    ):
        cc_rows.append(
            {
                "family": family,
                "view": view or "n/a",
                "coord_type": coord or "n/a",
                "k": k,
                "regime": regime,
                "n": n,
            }
        )

    task_counts = collections.Counter(i.task for i in instances)
    tokens = [i.meta.get("doc_tokens") or estimate_tokens(i.template) for i in instances]
    masked = [i.meta.get("masked_tokens_total", 0) for i in instances]
    extents = [(i.meta.get("distances") or {}).get("extent", 0) for i in instances]

    thin = [r for r in cc_rows if r["n"] < 20]

    lines = [
        "# SpanBench dataset datasheet",
        "",
        f"Built {len(instances)} instances with a target of {target}.",
        "",
        "## 1. Provenance and licensing",
        "",
        "| Track | Source | License | Retrieved as |",
        "|---|---|---|---|",
        "| CC (code) | MBPP | CC BY 4.0 | `mbpp.jsonl` from google-research/google-research |",
        "| CC (code) | HumanEval | MIT | `HumanEval.jsonl.gz` from openai/human-eval |",
        "| DC (prose) | English Wikipedia article intros (biographies, places, missions, organisations) | CC BY-SA 4.0 | MediaWiki API, per-page revision id recorded |",
        "",
        "The source datasets have separate terms. The table below identifies the article versions used in this build.",
        "",
        "### Wikipedia revisions used",
        "",
        _md_table(
            [
                {"page": b.origin_id, "revision": b.revision, "est_tokens": b.source_tokens}
                for b in bios
            ],
            ["page", "revision", "est_tokens"],
        ),
        "## 2. Gates applied before carving",
        "",
        "By default, the builder runs each program against its tests before grouping programs.",
        "",
        _md_table(
            [{"stage": k, "n": v} for k, v in sorted(code_stats.items())],
            ["stage", "n"],
        ),
        "### Bundling",
        "",
        "A bundle combines independent programs into one module. The builder runs the combined tests again.",
        "",
        _md_table(
            [{"outcome": k, "n": v} for k, v in sorted(bundle_stats.items())],
            ["outcome", "n"],
        ),
        "### Context-length band",
        "",
        f"Target length is {band_report['band'][0]} to {band_report['band'][1]} estimated tokens.",
        "",
        _md_table([band_report], list(band_report.keys())),
        "## 2b. Reference checks",
        "",
        "The verifier checks each reference answer and, where applicable, a second valid name.",
        "",
        (
            f"**{oracle['n_solvable']}/{oracle['n']} solvable "
            f"({oracle['n_solvable'] / max(1, oracle['n']):.2%}).**"
            if oracle
            else "Reference checks were skipped."
        ),
        "",
        (
            (
                "Failed reference checks (up to 20)\n\n"
                + _md_table(
                    [{"id": i, "reason": r} for i, r in oracle["failures"][:20]],
                    ["id", "reason"],
                )
            )
            if oracle and oracle["failures"]
            else ""
        ),
        "",
        "## 3. Coverage",
        "",
        "The table includes only groups with examples. An omitted group has no measured success rate.",
        "",
        _md_table(cc_rows, ["family", "view", "coord_type", "k", "regime", "n"]),
        "## 4. Per-task counts",
        "",
        _md_table([{"task": t, "n": n} for t, n in sorted(task_counts.items())], ["task", "n"]),
        "## 5. Document and span lengths",
        "",
        f"* Document length (est. tokens): {_dist(tokens)}",
        f"* Masked tokens per instance: {_dist(masked)}",
        f"* Span extent (chars, first hole start -> last hole end): {_dist(extents)}",
        "",
        "## 6. Known limitations",
        "",
    ]

    if thin:
        lines += [
            f"{len(thin)} of {len(cc_rows)} groups have fewer than 20 examples. "
            "Estimates for these groups are sensitive to individual examples.",
            "",
            _md_table(thin, ["family", "view", "coord_type", "k", "regime", "n"]),
        ]

    lines += [
        "* The available gap counts depend on the source programs. "
        "For signatures and calls, k includes the definition and each selected call. "
        "The coverage table lists the counts present in this build.",
        "* The programs and articles are public and may appear in training data.",
        "* Lengths are estimates. Mask counts can differ from the token count under a model's tokenizer.",
        "* The loader normalizes MBPP line endings and expands tabs to four spaces.",
        "* The prose builder groups repeated names by spelling and capitalization by default. "
        "It chooses a replacement absent from the document from a fixed list. "
        "These groups are generated automatically.",
        "* Python reference answers contain the original text at each gap. "
        "Other fills can also pass the constraints and tests.",
        "",
        "## 7. Reproducing",
        "",
        "```bash",
        "python scripts/build_dataset.py --target " + str(target),
        "```",
        "",
        "Sources are cached under `data/cache/`. A new fetch can return different Wikipedia revisions.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--target",
        type=int,
        default=1200,
        help="target number of instances before accounting for available sources",
    )
    p.add_argument("--outdir", default="data")
    p.add_argument("--mbpp-limit", type=int, default=None)
    p.add_argument("--humaneval-limit", type=int, default=None)
    p.add_argument("--per-cell", type=int, default=PER_CELL_CAP)
    p.add_argument(
        "--per-stratum",
        type=int,
        default=2,
        help="candidates taken per (k, regime) per document",
    )
    p.add_argument("--seed", type=int, default=20260823)
    p.add_argument(
        "--skip-oracle-check",
        action="store_true",
        help="skip the build-time solvability check (faster)",
    )
    p.add_argument(
        "--no-gate",
        action="store_true",
        help="skip initial program tests, later steps can still execute code",
    )
    args = p.parse_args(argv)

    outdir = Path(args.outdir)
    code_stats: collections.Counter = collections.Counter()

    print("loading code corpora (executing each program against its tests)...")
    mbpp = load_mbpp(limit=args.mbpp_limit, gate=not args.no_gate)
    he = load_humaneval(limit=args.humaneval_limit, gate=not args.no_gate)
    code_stats["mbpp_passed_gate"] = len(mbpp)
    code_stats["humaneval_passed_gate"] = len(he)
    print(f"  mbpp={len(mbpp)} humaneval={len(he)}")

    print("bundling into context-band modules...")
    bundles, bundle_stats = make_bundles(mbpp + he, verbose=False)
    code_stats["bundles_built"] = len(bundles)
    in_band, band_rep = filter_context_band(bundles, lo=BAND[0], hi=BAND[1])
    code_stats["bundles_in_band"] = len(in_band)
    print(f"  {len(bundles)} bundles, {len(in_band)} in band {BAND}")

    print("carving CC instances (view x coord_type x k x regime)...")
    cc = []
    for i, b in enumerate(in_band):
        try:
            cc.extend(
                build_code_instances(
                    b.source,
                    tests=b.tests,
                    entry="",
                    source_tag=b.tag,
                    seed=args.seed,
                    per_stratum=args.per_stratum,
                    views=VIEWS,
                    coord_types=(COORD_SAME_VALUE, COORD_STRUCTURAL),
                    start_index=i * 1000,
                )
            )
        except (SyntaxError, ValueError) as e:
            code_stats["bundles_carve_error"] += 1
            print(f"  {b.tag}: {type(e).__name__}: {e}", file=sys.stderr)
    print(f"  {len(cc)} CC instances")

    print("loading Wikipedia biographies...")
    bios = load_wikipedia_bios()
    print(f"  {len(bios)} bios")

    print("carving DC-a / DC-b instances...")
    dc = []
    prose_stats: collections.Counter = collections.Counter()
    for i, b in enumerate(bios):
        # Apply both mask rules to repeated names.
        for vi, policy in enumerate(VIEWS):
            got = carve_prose.build_instances(
                b.text,
                source_tag=b.tag,
                seed=args.seed,
                per_stratum=args.per_stratum,
                policy=policy,
                variants=("DC-a",),
                start_index=i * 1000 + vi * 250,
            )
            dc.extend(got)
            prose_stats[f"DC-a_{policy.view}"] += len(got)
        # A rename has no mask-length setting. Generate each task once.
        got = carve_prose.build_instances(
            b.text,
            source_tag=b.tag,
            seed=args.seed,
            per_stratum=args.per_stratum,
            variants=("DC-b",),
            start_index=i * 1000 + 750,
        )
        dc.extend(got)
        prose_stats["DC-b"] += len(got)
    print(f"  {len(dc)} DC instances")

    everything = cc + dc
    everything, n_dupes = dedupe(everything)
    if n_dupes:
        print(
            f"deduplicated {n_dupes} instance(s) whose canvas floor made two "
            f"mask policies coincide"
        )
    print(f"balancing {len(everything)} instances to <= {args.per_cell} per cell...")
    kept = balance(everything, per_cell=args.per_cell, seed=args.seed)

    # Lower the cap across groups to avoid dropping only the last sources.
    if len(kept) > args.target:
        per = args.per_cell
        while len(kept) > args.target and per > 1:
            per = max(1, int(per * 0.9))
            kept = balance(everything, per_cell=per, seed=args.seed)
        print(f"  tightened per-cell cap to {per}")
    print(f"  kept {len(kept)}")

    ids = [i.id for i in kept]
    dupes = [i for i, n in collections.Counter(ids).items() if n > 1]
    if dupes:
        print(f"FATAL: {len(dupes)} duplicate task ids, e.g. {dupes[:3]}", file=sys.stderr)
        return 1

    # Check for duplicate content independently of task IDs.
    content = collections.Counter(content_key(i) for i in kept)
    clones = [c for c, n in content.items() if n > 1]
    if clones:
        example = [i.id for i in kept if content_key(i) == clones[0]][:4]
        print(
            f"FATAL: {len(clones)} groups of instances share identical "
            f"content under different ids, e.g. {example}",
            file=sys.stderr,
        )
        return 1

    n = write_jsonl(outdir / "instances.jsonl", kept)
    write_jsonl(outdir / "instances.public.jsonl", [i.public() for i in kept])
    print(f"wrote {n} -> {outdir / 'instances.jsonl'} (+ .public)")

    oracle = None
    if not args.skip_oracle_check:
        print("verifying every instance against its own reference answer...")
        oracle = oracle_check(kept)
        print(f"  solvable: {oracle['n_solvable']}/{oracle['n']}")
        for iid, why in oracle["failures"][:10]:
            print(f"  UNSOLVABLE {iid}: {why}", file=sys.stderr)

    sheet = datasheet(
        kept,
        code_stats=dict(code_stats),
        prose_stats=dict(prose_stats),
        bundle_stats=bundle_stats,
        band_report=band_rep.as_dict(),
        bios=bios,
        target=args.target,
        oracle=oracle,
    )
    (outdir / "DATASHEET.md").write_text(sheet, encoding="utf-8")
    print(f"wrote {outdir / 'DATASHEET.md'}")

    grid = collections.Counter(_cell_of(i) for i in kept)
    ks = sorted({c[3] for c in grid if c[3] is not None})
    print(f"\ncells filled: {len(grid)}   families: {sorted({c[0] for c in grid})}")
    print(
        f"k present: {ks}  (CC sweep targets VALID_K={list(VALID_K)}; "
        f"DC counts depend on the mentions in each document)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
