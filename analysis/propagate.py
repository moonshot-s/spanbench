"""Copy the first identifier from each saved response to every matching gap.

Only valid identifiers are inserted into the original programs. Run the
program tests in an isolated environment.
"""

import keyword
import os
import re
import tempfile
from common import instances, runs, write, HERE
from spanbench.runners.ar_repair import _first_json_object, _strip_fence
from spanbench.runners.dllm_native import marker_layout
from spanbench.verifiers import verify


def propagate():
    items = instances("dev")
    models = runs("dev", items)
    out = []
    for key in ["ar_seq", "ar_seq_chat"]:
        for i, x in items.items():
            if x.verify["kind"] != "code" or x.meta["view"] != "F-S" or x.meta["k"] == 1:
                continue
            r = models[key][i]
            start = str(marker_layout(x.template, x.holes)[0][2])
            a = r["rounds"][0]
            assert len(a["raw"]) < 800
            obj = _first_json_object(_strip_fence(a["raw"]))
            assert bool(obj) == a["parse_ok"]
            assert not obj or start in obj
            v = str((obj or {}).get(start) or "").strip()
            valid = v.isidentifier() and not keyword.iskeyword(v)
            if valid and not re.fullmatch("[a-zA-Z][a-zA-Z0-9_]*", v):
                raise ValueError("Unexpected identifier")
            passed = valid and verify(x, {str(h["id"]): v for h in x.holes}).ok
            assert not r["success"] or passed
            out.append(
                dict(
                    system=key,
                    k=x.meta["k"],
                    id=i,
                    first_valid=int(valid),
                    sequential=int(r["success"]),
                    propagate=int(passed),
                )
            )
    write("propagate.csv", out)
    for key in ["ar_seq", "ar_seq_chat"]:
        for k in [2, 4, 8]:
            rows = [r for r in out if r["system"] == key and r["k"] == k]
            print(
                key,
                k,
                len(rows),
                {
                    s: sum(r[s] for r in rows)
                    for s in ("first_valid", "sequential", "propagate")
                },
            )


if __name__ == "__main__":
    temp = HERE / "tmp" / "propagate"
    temp.mkdir(exist_ok=True, parents=True)
    tempfile.tempdir = os.environ["TMPDIR"] = str(temp)
    propagate()
