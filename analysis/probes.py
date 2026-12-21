"""Test the verifiers with controlled changes to reference answers.

The checks execute benchmark programs. Run them in an isolated environment.
"""

import ast
import collections
import os
import tempfile
import warnings
from common import HERE, instances, write
from exact import exact_edit
from spanbench.verifiers import verify
from spanbench.runners.ar_repair import splice_patch
from spanbench.generation.schema import substitute


def collide(inst):
    # Duplicate parameters are invalid even if the name is otherwise legal.
    if inst.meta["kind"] != "arg":
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree = ast.parse(substitute(inst.template, {h["id"]: "SpanName" for h in inst.holes}))
    for f in ast.walk(tree):
        if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)):
            params = [a.arg for a in f.args.posonlyargs + f.args.args + f.args.kwonlyargs]
            if "SpanName" in params and len(params) > 1:
                return next(p for p in params if p != "SpanName")
    return None


def run():
    records = []
    for split in ("dev", "held"):
        for i, x in instances(split).items():
            kind = x.verify["kind"]

            def add(probe, ok):
                records.append(
                    dict(split=split, id=i, task=kind, probe=probe, accepted=int(ok))
                )

            if x.target_spans:
                goal = x.verify["rename_to"]
                fills = {str(j): goal for j in range(len(x.target_spans))}
                add("splice", exact_edit(x, splice_patch(x, fills)))
                for tag, first, second in [
                    ("delete", "", ""),
                    ("misplaced", "", goal + " " + goal),
                    ("extra", "Hall of " + goal, goal),
                    ("stale", x.verify["original_surface"], goal),
                ]:
                    doc = splice_patch(x, {**fills, "0": first, "1": second})
                    add(tag, exact_edit(x, doc))
                    add("old_" + tag, verify(x, doc).ok)
                continue
            mapping = {str(h["id"]): "SpanName" for h in x.holes}
            first = next(iter(mapping))
            add("empty", verify(x, {**mapping, first: ""}).ok)
            if kind == "code_structural":
                continue
            assert "SpanName" not in x.template + x.verify.get("tests", "")
            add("repeat", verify(x, mapping).ok)
            if len(mapping) > 1:
                add("inconsistent", verify(x, {**mapping, first: "OtherName"}).ok)
            if kind == "code" and (v := collide(x)):
                add("duplicate_parameter", verify(x, dict.fromkeys(mapping, v)).ok)
    write("probes.csv", records)
    counts = collections.defaultdict(list)
    for r in records:
        counts[r["split"], r["task"], r["probe"]].append(r["accepted"])
    summary = [
        dict(split=k[0], task=k[1], probe=k[2], accepted=sum(v), total=len(v))
        for k, v in sorted(counts.items())
    ]
    write("probe_summary.csv", summary)
    for r in summary:
        print(*r.values())


if __name__ == "__main__":
    temp = HERE / "tmp" / "probes"
    temp.mkdir(exist_ok=True, parents=True)
    tempfile.tempdir = os.environ["TMPDIR"] = str(temp)
    run()
