"""Retry names from the first answer under a shared limit on attempts.

Only validated ASCII identifiers are inserted into the recorded programs.
Run the program tests in an isolated environment.
"""

import keyword
import os
import re
import tempfile
from collections import Counter

from common import check_inputs, HERE, instances, runs, write
from spanbench.runners.ar_repair import _first_json_object, _strip_fence, parse_response
from spanbench.runners.dllm_native import marker_layout
from spanbench.verifiers import check_constraints, verify


def normalize(z):
    return {str(k): v.strip() for k, v in z.items()}


def response(x, r, system, order):
    # The independent diffusion run records constraints for each failed first answer.
    steps = r["rounds"]
    if system == "dreamcoder":
        assert len(steps) == 1 and steps[0]["parse_ok"]
        d = r["details"]["verify"]
        if "fills" not in d:
            # If identical names already failed the tests, copying one cannot help.
            assert x.verify["kind"] == "code" and d["returncode"] != 0
            assert {c["type"] for c in x.constraints} >= {
                "equal",
                "python_identifier",
            } or len(order) == 1
            return None, "already_equal"
        z = normalize(d["fills"])
        assert not check_constraints(x, z).ok
        return z, "constraint_record"
    if system == "ar_seq":
        z = {}
        for hid, step in zip(order, steps, strict=True):
            assert len(step["raw"]) < 800
            obj = _first_json_object(_strip_fence(step["raw"]))
            assert (obj is not None) == step["parse_ok"]
            val = obj.get(hid) if obj else None
            if val is None and obj:
                val = next(iter(obj.values()))
            z[hid] = "" if val is None else str(val)
        return normalize(z), "separate"
    assert len(steps[0]["raw"]) < 800
    z, _ = parse_response(x, steps[0]["raw"])
    assert (z is not None) == steps[0]["parse_ok"]
    if z is None:
        return None, "parse_failure"
    return normalize(z), "joint"


def proposals(z, order):
    if z is None:
        return []
    values = dict.fromkeys(z.get(k, "") for k in order)
    out = []
    for v in values:
        if not v:
            continue
        candidate = dict.fromkeys(order, v)
        if candidate != z:
            out.append(candidate)
    return out[:3]


def check(x, candidate):
    # A parse or constraint failure also counts as an attempt.
    v = next(iter(candidate.values()))
    if (
        x.verify["kind"] == "code"
        and v.isidentifier()
        and not keyword.iskeyword(v)
        and (not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", v) or v.startswith("__"))
    ):
        raise ValueError("Unexpected candidate in archived test")
    if not check_constraints(x, candidate).ok:
        return 0
    if x.verify["kind"] == "code":
        assert re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", v) and not v.startswith("__")
    return int(verify(x, candidate).ok)


def common(x, r, system):
    """Return the first success index (zero on failure), attempts used and answer source."""
    order = [str(h) for _, _, h in marker_layout(x.template, x.holes)]
    assert len(order) == len(x.holes) == x.meta["k"]
    assert len(order) == 1 or any(c["type"] == "equal" for c in x.constraints)
    ok = r["success"] if system == "ar_seq" else r["rounds"][0]["ok"]
    if ok:
        return 1, 1, "initial_pass"
    z, origin = response(x, r, system, order)
    used = 1
    for revised in proposals(z, order):
        used += 1
        if check(x, revised):
            return used, used, origin
    return 0, used, origin


def make():
    check_inputs()
    rows = []
    for split in ("dev", "held"):
        items = instances(split)
        models = runs(split, items)
        for i, x in items.items():
            kind = x.verify["kind"]
            if kind == "locality":
                continue
            base = {
                "split": split,
                "id": i,
                "source": x.meta["source"],
                "kind": kind,
                "k": x.meta["k"],
                "view": x.meta["view"],
                "region": x.meta["regime"],
            }

            def save(policy, system, hit, used, origin, base=base):
                assert 0 <= hit <= used <= 4 and (hit == 0 or used == hit)
                rows.append(
                    {
                        **base,
                        "policy": policy,
                        "system": system,
                        "first_pass": hit,
                        "attempts": used,
                        "origin": origin,
                    }
                )

            for system in ("dllm_revise", "ar_repair", "ar_repair_chat"):
                if system not in models:
                    assert split == "held" and system == "ar_repair"
                    continue
                r = models[system][i]
                t = r["rounds"]
                assert [a["round"] for a in t] == list(range(1, len(t) + 1))
                assert not any(a["ok"] for a in t[:-1])
                assert r["success"] == t[-1]["ok"]
                assert r["success"] or (len(t) == 4 and r["stopped_by"] == "rounds")
                save(
                    "native",
                    system,
                    len(t) if r["success"] else 0,
                    len(t),
                    "archived_path",
                )
            if kind not in ("code", "prose_consistency"):
                continue
            for system in ("dreamcoder", "ar_repair", "ar_repair_chat", "ar_seq"):
                if system not in models:
                    assert split == "held" and system in ("ar_seq", "ar_repair")
                    continue
                r = models[system][i]
                save("common", system, *common(x, r, system))
    write("budget_rows.csv", rows)
    print("Origins", Counter(r["origin"] for r in rows))
    for key in sorted({(r["policy"], r["split"], r["system"]) for r in rows}):
        sub = [r for r in rows if (r["policy"], r["split"], r["system"]) == key]
        by = [sum(0 < r["first_pass"] <= t for r in sub) for t in (1, 2, 3, 4)]
        print(*key, len(sub), by)


if __name__ == "__main__":
    (HERE / "tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HERE / "tmp") as td:
        tempfile.tempdir = os.environ["TMPDIR"] = td
        make()
