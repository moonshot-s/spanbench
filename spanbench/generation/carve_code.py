"""Build Python infilling tasks from identifiers, signatures and calls.

In same_value tasks, all gaps refer to one identifier. A structural task
pairs a parameter list with the arguments at its call sites. Store the gap
count, distance, mask rule and source with each instance.
"""

from __future__ import annotations

import ast
import re
from dataclasses import asdict, dataclass

from spanbench.generation.geometry import (
    DEFAULT_BINS,
    DistanceBins,
    SpanGeometry,
    measure,
    stratify,
)
from spanbench.generation.schema import Hole, Instance, marker, render_canvas
from spanbench.taskids import VALID_K, make_task_id

# Eight slots divide evenly among one, two, four or eight gaps.
MASK_BUDGET = 8

# Report repeated names separately from signatures and calls.
COORD_SAME_VALUE = "same_value"
COORD_STRUCTURAL = "structural"

Span = tuple[int, int]


# Count words and punctuation separately.
_TOKENISH_RE = re.compile(r"\w+|[^\w\s]")


def estimate_tokens(text: str) -> int:
    """Estimate length from characters and lexical tokens, keeping the larger estimate."""
    if not text:
        return 1
    by_chars = round(len(text) / 3.5)
    by_pieces = len(_TOKENISH_RE.findall(text))
    return max(1, by_chars, by_pieces)


# F-S fixes slots per gap. F-T fixes the total across gaps.
_VIEW_OF_MODE = {
    "constant_per_hole": "F-S",
    "constant_total": "F-T",
    "oracle": "oracle",  # Uses the reference length.
}


@dataclass(frozen=True)
class MaskPolicy:
    """Allocate mask tokens to gaps.

    constant_total divides the budget equally. constant_per_hole gives each
    gap the same size regardless of gap count. oracle estimates the length
    from the reference name. A per-gap cap can reduce the allocated total.
    """

    mode: str = "constant_total"
    budget: int = MASK_BUDGET
    per_hole: int = 2
    max_per_hole: int | None = None

    @property
    def view(self) -> str:
        return _VIEW_OF_MODE.get(self.mode, self.mode)

    def slots(self, k: int, gold_name: str) -> list[int]:
        """Slot count per hole, as a list of length k."""
        if k < 1:
            raise ValueError("k must be >= 1")
        if self.mode == "constant_total":
            if self.budget % k:
                raise ValueError(
                    f"mask budget {self.budget} is not divisible by k={k}; the "
                    f"constant-total control would be inexact. Use a budget "
                    f"divisible by every k in {VALID_K}, or mode='constant_per_hole'."
                )
            per = self.budget // k
            if self.max_per_hole is not None:
                per = min(per, self.max_per_hole)
            return [per] * k
        if self.mode == "constant_per_hole":
            return [self.per_hole] * k
        if self.mode == "oracle":
            return [estimate_tokens(gold_name)] * k
        raise ValueError(f"unknown mask policy mode {self.mode!r}")

    def exact_total(self, k: int, gold_name: str) -> bool:
        """Check whether a per-gap cap changed the total under constant_total."""
        if self.mode != "constant_total":
            return True
        return sum(self.slots(k, gold_name)) == self.budget


DEFAULT_POLICY = MaskPolicy()

VIEW_FS = MaskPolicy(mode="constant_per_hole", per_hole=3)
VIEW_FT = MaskPolicy(mode="constant_total", budget=MASK_BUDGET)

VIEWS = (VIEW_FS, VIEW_FT)


# Map syntax nodes to the kind of name they define.
_DEF_ROLE = "def"
_USE_ROLE = "use"


@dataclass(frozen=True)
class Site:
    start: int
    end: int
    role: str  # "def" (binding) | "use" (read)

    @property
    def span(self) -> Span:
        return (self.start, self.end)


def _line_offsets(source: str) -> list[int]:
    offs = [0]
    for ln in source.splitlines(keepends=True):
        offs.append(offs[-1] + len(ln))
    return offs


def name_sites(source: str, name: str) -> list[Site]:
    """Return identifier occurrences and their roles, excluding comments and strings."""
    tree = ast.parse(source)
    offs = _line_offsets(source)

    def to_char(lineno: int, col: int) -> int:
        return offs[lineno - 1] + col

    sites: dict[Span, str] = {}

    def add(start: int, end: int, role: str) -> None:
        # A position already seen as a binding stays a binding.
        if sites.get((start, end)) != _DEF_ROLE:
            sites[(start, end)] = role

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == name:
            s = to_char(node.lineno, node.col_offset)
            role = _USE_ROLE if isinstance(node.ctx, ast.Load) else _DEF_ROLE
            add(s, s + len(name), role)
        elif (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.name == name
        ):
            # The name follows the def, async def or class keyword.
            line_start = to_char(node.lineno, node.col_offset)
            idx = source.index(name, line_start)
            add(idx, idx + len(name), _DEF_ROLE)
        elif isinstance(node, ast.arg) and node.arg == name:
            s = to_char(node.lineno, node.col_offset)
            add(s, s + len(name), _DEF_ROLE)

    return [Site(s, e, r) for (s, e), r in sorted(sites.items())]


def _classify_topology(sites: list[Site]) -> str:
    """A star has one binding. A chain has multiple bindings."""
    n_def = sum(1 for s in sites if s.role == _DEF_ROLE)
    if n_def <= 1:
        return "star"
    return "chain"


@dataclass(frozen=True)
class Candidate:
    name: str
    kind: str  # "function" | "class" | "variable" | "arg"
    sites: list[Site]
    topology: str
    geometry: SpanGeometry

    @property
    def k(self) -> int:
        return len(self.sites)

    @property
    def spans(self) -> list[Span]:
        return [s.span for s in self.sites]


def referenced_in_tests(name: str, tests: str) -> bool:
    """Check whether the tests mention this name as a whole word.

    Renaming a function called directly by a test can break the test even
    if the new name is consistent throughout the source.
    """
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", tests) is not None


# Prefer functions and classes, then local variables, then parameters.
_KIND_RANK = {"function": 0, "class": 1, "variable": 2, "arg": 3}


def _declared_kinds(source: str) -> dict[str, str]:
    tree = ast.parse(source)
    kinds: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            kinds.setdefault(node.name, "function")
        elif isinstance(node, ast.ClassDef):
            kinds.setdefault(node.name, "class")
        elif isinstance(node, ast.arg):
            kinds.setdefault(node.arg, "arg")
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            kinds.setdefault(node.id, "variable")
    return kinds


def candidates(
    source: str,
    *,
    k: int | None = None,
    topology: str | None = "star",
    bins: DistanceBins = DEFAULT_BINS,
    skip_dunder: bool = True,
) -> list[Candidate]:
    """List identifiers by kind, site count and name.

    An optional k requires exactly k sites. Set topology to None to include
    both single and repeated bindings.
    """
    kinds = _declared_kinds(source)
    out: list[Candidate] = []
    for name in sorted(kinds):
        if skip_dunder and name.startswith("__"):
            continue
        sites = name_sites(source, name)
        if not sites:
            continue
        if k is not None and len(sites) != k:
            continue
        topo = _classify_topology(sites)
        if topology is not None and topo != topology:
            continue
        out.append(
            Candidate(
                name=name,
                kind=kinds[name],
                sites=sites,
                topology=topo,
                geometry=measure(source, [s.span for s in sites], bins),
            )
        )
    out.sort(key=lambda c: (_KIND_RANK.get(c.kind, 9), c.k, c.name))
    return out


def candidate_names(source: str, min_uses: int = 2, max_uses: int = 6) -> list[str]:
    """Return names with site counts between min_uses and max_uses, inclusive."""
    return [
        c.name for c in candidates(source, k=None, topology=None) if min_uses <= c.k <= max_uses
    ]


def carve(
    source: str,
    candidate: Candidate | str,
    *,
    tests: str,
    entry: str,
    seed: int,
    source_tag: str,
    task_id: str | None = None,
    index: int = 0,
    family: str = "CC",
    tag: str | None = None,
    policy: MaskPolicy = DEFAULT_POLICY,
    bins: DistanceBins = DEFAULT_BINS,
    mask_sites: list[int] | None = None,
) -> Instance:
    """Mask all occurrences of a candidate name or just the selected sites.

    A partial mask leaves the original name visible, so the verifier requires
    that exact name. With all sites masked, the replacements must agree.
    """
    if isinstance(candidate, str):
        sites = name_sites(source, candidate)
        if not sites:
            raise ValueError(f"identifier {candidate!r} not found in source")
        candidate = Candidate(
            name=candidate,
            kind=_declared_kinds(source).get(candidate, "variable"),
            sites=sites,
            topology=_classify_topology(sites),
            geometry=measure(source, [s.span for s in sites], bins),
        )

    all_sites = candidate.sites
    if mask_sites is None:
        masked = list(range(len(all_sites)))
    else:
        masked = sorted(set(mask_sites))
        if not masked or any(i < 0 or i >= len(all_sites) for i in masked):
            raise ValueError(f"mask_sites {mask_sites} out of range for k={len(all_sites)}")
    partial = len(masked) < len(all_sites)

    # Visible sites already require the original name.
    if not partial and referenced_in_tests(candidate.name, tests):
        raise ValueError(
            f"{candidate.name!r} is referenced by the tests, so an "
            f"equality-constrained instance built from it is secretly "
            f"answer-pinned; exclude it or mask a strict subset of sites"
        )

    chosen = [all_sites[i] for i in masked]
    k = len(chosen)
    geom = measure(source, [s.span for s in chosen], bins)
    slots = policy.slots(k, candidate.name)

    holes = [
        Hole(
            id=i,
            start=s.start,
            end=s.end,
            gold_len=s.end - s.start,
            canvas_tokens=slots[i],
            role=s.role,
        )
        for i, s in enumerate(chosen)
    ]

    # Replace later spans first so earlier offsets stay valid.
    template = source
    for h in sorted(holes, key=lambda h: h.start, reverse=True):
        template = template[: h.start] + marker(h.id) + template[h.end :]

    hole_ids = [h.id for h in holes]
    if partial:
        # Some sites are still visible, so the answer is the gold name.
        constraints = [
            {"type": "exact", "holes": hole_ids, "value": candidate.name},
            {"type": "python_identifier", "holes": hole_ids},
        ]
    else:
        constraints = [
            {"type": "equal", "holes": hole_ids},
            {"type": "python_identifier", "holes": hole_ids},
        ]

    if task_id is None:
        task_id = make_task_id(
            family,
            slug=source_tag,
            index=index,
            k=k if family == "CC" else None,
            regime=geom.regime if family in ("CC", "DC-a", "DC-b") else None,
            tag=tag,
        )

    masked_tokens_total = sum(slots)
    meta = {
        "k": k,
        "seed": seed,
        "source": source_tag,
        # Span and document measurements.
        "view": policy.view,
        "coord_type": COORD_SAME_VALUE,
        "masked_tokens_total": masked_tokens_total,
        "exact_total": policy.exact_total(k, candidate.name),
        "canvas_tokens": slots,
        "mask_policy": asdict(policy),
        "span_lens": geom.span_lens,
        "distances": geom.as_meta(),
        "regime": geom.regime,
        "topology": candidate.topology,
        "kind": candidate.kind,
        "n_sites_total": len(all_sites),
        "partial_mask": partial,
        "source_chars": len(source),
        "source_lines": source.count("\n") + 1,
        # Instance.public() removes the reference answers.
        "gold_name": candidate.name,
    }

    return Instance(
        task="CC_ident_consistency",
        id=task_id,
        template=template,
        holes=[asdict(h) for h in holes],
        constraints=constraints,
        verify={"kind": "code", "tests": tests, "entry": entry},
        meta=meta,
    )


@dataclass(frozen=True)
class SignatureCandidate:
    """A parameter list and the argument lists of calls to the same function."""

    name: str
    param_span: Span
    call_spans: list[Span]
    params: list[str]
    geometry: SpanGeometry

    @property
    def k(self) -> int:
        return 1 + len(self.call_spans)

    @property
    def spans(self) -> list[Span]:
        return [self.param_span] + list(self.call_spans)

    @property
    def gold_text(self) -> str:
        return ", ".join(self.params)


def _simple_params(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str] | None:
    """Return the names in a simple positional parameter list, or None."""
    a = fn.args
    if a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or a.defaults:
        return None
    if any(arg.annotation is not None for arg in a.args):
        return None
    if not a.args:
        return None  # nothing to agree about
    return [arg.arg for arg in a.args]


def _overlaps(a: Span, b: Span) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def signature_candidates(
    source: str,
    *,
    k: int | None = None,
    bins: DistanceBins = DEFAULT_BINS,
    skip_dunder: bool = True,
) -> list[SignatureCandidate]:
    """Find functions with a maskable parameter list and nonoverlapping calls.

    If specified, k includes the definition. Skip unpacked arguments because
    their count cannot be determined from the call alone.
    """
    tree = ast.parse(source)
    offs = _line_offsets(source)

    def to_char(lineno: int, col: int) -> int:
        return offs[lineno - 1] + col

    funcs: dict[str, list[str]] = {}
    param_spans: dict[str, Span] = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if skip_dunder and node.name.startswith("__"):
            continue
        params = _simple_params(node)
        if params is None or node.name in funcs:
            continue
        name_at = source.index(node.name, to_char(node.lineno, node.col_offset))
        try:
            open_p = source.index("(", name_at + len(node.name))
            close_p = source.index(")", open_p)
        except ValueError:
            continue
        if open_p + 1 >= close_p:
            continue
        funcs[node.name] = params
        param_spans[node.name] = (open_p + 1, close_p)

    calls: dict[str, list[Span]] = {name: [] for name in funcs}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        name = node.func.id
        if name not in funcs:
            continue
        if any(isinstance(a, ast.Starred) for a in node.args):
            continue
        if any(kw.arg is None for kw in node.keywords):
            continue
        if not node.args and not node.keywords:
            continue
        func_end = to_char(node.func.end_lineno, node.func.end_col_offset)
        call_end = to_char(node.end_lineno, node.end_col_offset)
        try:
            open_p = source.index("(", func_end)
        except ValueError:
            continue
        close_p = call_end - 1
        if source[close_p] != ")" or open_p + 1 >= close_p:
            continue
        calls[name].append((open_p + 1, close_p))

    out: list[SignatureCandidate] = []
    for name in sorted(funcs):
        spans = sorted(set(calls[name]))
        # Keep the outer call if argument lists overlap.
        keep: list[Span] = []
        for s in spans:
            if not any(_overlaps(s, t) for t in keep):
                keep.append(s)
        if not keep:
            continue
        if k is not None and 1 + len(keep) != k:
            continue
        all_spans = [param_spans[name]] + keep
        out.append(
            SignatureCandidate(
                name=name,
                param_span=param_spans[name],
                call_spans=keep,
                params=funcs[name],
                geometry=measure(source, all_spans, bins),
            )
        )
    out.sort(key=lambda c: (c.k, c.name))
    return out


def carve_signature(
    source: str,
    candidate: SignatureCandidate | str,
    *,
    tests: str,
    entry: str,
    seed: int,
    source_tag: str,
    task_id: str | None = None,
    index: int = 0,
    family: str = "CC",
    tag: str | None = None,
    policy: MaskPolicy = DEFAULT_POLICY,
    bins: DistanceBins = DEFAULT_BINS,
) -> Instance:
    """Mask the parameter list as gap 0 and the call arguments as gaps 1 through k-1.

    The minimum number of slots for each gap depends on the reference text.
    Record when this changes the requested allocation.
    """
    if isinstance(candidate, str):
        pool = [c for c in signature_candidates(source, bins=bins) if c.name == candidate]
        if not pool:
            raise ValueError(
                f"{candidate!r} is not a structural-agreement candidate in this "
                f"source (needs a plain positional signature and at least one "
                f"non-empty, non-nested call site)"
            )
        candidate = pool[0]

    spans = candidate.spans
    k = len(spans)
    geom = measure(source, spans, bins)
    slots = policy.slots(k, candidate.gold_text)

    # Each parameter or argument list needs room for its own reference answer.
    gold_texts = [source[a:b] for a, b in spans]
    floored = [max(n, estimate_tokens(g)) for n, g in zip(slots, gold_texts)]
    canvas_floored = floored != slots
    slots = floored

    holes = [
        Hole(
            id=i,
            start=s,
            end=e,
            gold_len=e - s,
            canvas_tokens=slots[i],
            role=("def" if i == 0 else "use"),
        )
        for i, (s, e) in enumerate(spans)
    ]

    # Sort by position because a call can precede the function definition.
    template = source
    for h in sorted(holes, key=lambda h: h.start, reverse=True):
        template = template[: h.start] + marker(h.id) + template[h.end :]

    constraints = [
        {
            "type": "structural_agreement",
            "holes": [h.id for h in holes],
            "def_hole": 0,
            "call_holes": [h.id for h in holes[1:]],
        }
    ]

    if task_id is None:
        task_id = make_task_id(
            family,
            slug=source_tag,
            index=index,
            k=k if family == "CC" else None,
            regime=geom.regime if family in ("CC", "DC-a", "DC-b") else None,
            tag=tag,
        )

    meta = {
        "k": k,
        "seed": seed,
        "source": source_tag,
        # Span and document measurements.
        "view": policy.view,
        "coord_type": COORD_STRUCTURAL,
        "masked_tokens_total": sum(slots),
        # Record whether the final total still matches the requested budget.
        "exact_total": (policy.exact_total(k, candidate.gold_text) and not canvas_floored),
        "canvas_floored": canvas_floored,
        "canvas_tokens": slots,
        "mask_policy": asdict(policy),
        "span_lens": geom.span_lens,
        "distances": geom.as_meta(),
        "regime": geom.regime,
        # Each call refers to the same definition.
        "topology": "star",
        "kind": "signature",
        "n_sites_total": k,
        "partial_mask": False,
        "n_params": len(candidate.params),
        "source_chars": len(source),
        "source_lines": source.count("\n") + 1,
        # Instance.public() removes the reference answers.
        "gold_name": candidate.name,
        "gold_params": list(candidate.params),
        # The signature and each call have separate reference text.
        "gold_fills": {str(i): source[s:e] for i, (s, e) in enumerate(spans)},
    }

    return Instance(
        task="CC_signature_agreement",
        id=task_id,
        template=template,
        holes=[asdict(h) for h in holes],
        constraints=constraints,
        verify={"kind": "code_structural", "tests": tests, "entry": entry},
        meta=meta,
    )


def build_instances(
    source: str,
    *,
    tests: str,
    entry: str,
    source_tag: str,
    seed: int = 0,
    ks: tuple[int, ...] = VALID_K,
    per_stratum: int = 1,
    policy: MaskPolicy | None = None,
    views: tuple[MaskPolicy, ...] = VIEWS,
    coord_types: tuple[str, ...] = (COORD_SAME_VALUE, COORD_STRUCTURAL),
    bins: DistanceBins = DEFAULT_BINS,
    topology: str | None = "star",
    start_index: int = 0,
) -> list[Instance]:
    """Generate tasks for each mask rule, task type, gap count and distance group."""
    view_policies = (policy,) if policy is not None else views
    out: list[Instance] = []
    idx = start_index
    for pol in view_policies:
        for coord in coord_types:
            for k in ks:
                if coord == COORD_SAME_VALUE:
                    pool = [
                        c
                        for c in candidates(source, k=k, topology=topology, bins=bins)
                        if not referenced_in_tests(c.name, tests)
                    ]
                else:
                    # A structural task needs a definition and at least one call.
                    if k < 2:
                        continue
                    pool = signature_candidates(source, k=k, bins=bins)
                buckets = stratify(
                    pool, key=lambda c: c.geometry.regime, per_stratum=per_stratum
                )
                for regime in ("near", "mid", "far"):
                    for cand in buckets.get(regime, []):
                        fn = carve if coord == COORD_SAME_VALUE else carve_signature
                        out.append(
                            fn(
                                source,
                                cand,
                                tests=tests,
                                entry=entry,
                                seed=seed,
                                source_tag=source_tag,
                                index=idx,
                                policy=pol,
                                bins=bins,
                            )
                        )
                        idx += 1
    return out


def coverage(
    instances: list[Instance], *, by: tuple[str, ...] = ("k", "regime")
) -> dict[tuple, int]:
    """Count instances by the requested fields, defaulting to gap count and distance."""
    cells: dict[tuple, int] = {}
    for inst in instances:
        key = tuple(inst.meta.get(field) for field in by)
        cells[key] = cells.get(key, 0) + 1
    return cells


if __name__ == "__main__":
    demo = (
        "def running_total(nums):\n"
        "    total = 0\n"
        "    out = []\n"
        "    for n in nums:\n"
        "        total += n\n"
        "        out.append(total)\n"
        "    return out\n"
        "\n"
        "def twice(x):\n"
        "    return running_total(running_total(x))\n"
    )
    print("-- all candidates (any topology) --")
    for c in candidates(demo, topology=None):
        print(
            f"  {c.name:16s} kind={c.kind:9s} k={c.k} topo={c.topology:5s} "
            f"extent={c.geometry.extent:3d} regime={c.geometry.regime}"
        )

    print("\n-- signature <-> call-site candidates (coord_type=structural) --")
    for c in signature_candidates(demo):
        print(f"  {c.name:16s} k={c.k} params={c.params} regime={c.geometry.regime}")

    tests = "assert running_total([1,2])==[1,3]\nassert twice([1,2])==[1,4]"
    print("\n-- groups by view, task type, gap count and distance --")
    batch = build_instances(demo, tests=tests, entry="twice", source_tag="running_total")
    for inst in batch:
        print(
            f"  {inst.id:34s} view={inst.meta['view']:4s} "
            f"coord={inst.meta['coord_type']:10s} k={inst.meta['k']} "
            f"masked_total={inst.meta['masked_tokens_total']:2d} "
            f"exact={str(inst.meta['exact_total']):5s} "
            f"canvas={inst.meta['canvas_tokens']}"
        )
    print("  coverage (k, regime):", coverage(batch))
    print("  coverage (full grid):", coverage(batch, by=("view", "coord_type", "k", "regime")))

    print("\n-- one carved template --")
    inst = carve(demo, "n", tests=tests, entry="twice", seed=0, source_tag="running_total")
    print(inst.id)
    print(inst.template)
    print("canvas rendered:", repr(render_canvas(inst.template, inst.holes, "[M]")[:80]))

    print("\n-- gap count does not divide the token budget --")
    try:
        carve(
            demo,
            "running_total",
            tests=tests,
            entry="twice",
            seed=0,
            source_tag="running_total",
        )
    except ValueError as e:
        print("  ValueError:", str(e)[:80], "...")
