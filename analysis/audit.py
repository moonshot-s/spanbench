"""Rescore the recorded rename attempts without generating new answers."""

import collections
import statistics
from common import instances, runs, write
from exact import exact_edit, exact_patch, expected
from spanbench.runners.ar_repair import parse_response, _first_json_object, _strip_fence
from spanbench.verifiers.prose import verify_locality


def score(x, system, attempt):
    """Distinguish missing text from parse failures before comparing full responses."""
    raw = attempt["raw"]
    patch = system.startswith("ar_patch")
    ar = patch or system.startswith("ar_repair")
    assert len(raw) <= 800
    if not ar:
        # The diffusion logs end in the prompt, before the edited document.
        assert (
            len(raw) == 800
            and "--- REWRITTEN DOCUMENT (fill every masked region) ---\n" not in raw
        )
        return dict(status="header_only", exact=None, byte_exact=None, trace=None, category="")
    # A complete JSON object can precede a truncated explanation.
    obj = _first_json_object(_strip_fence(raw)) if patch else None
    if len(raw) == 800 and obj is None:
        return dict(status="capped", exact=None, byte_exact=None, trace=None, category="")
    doc, err = parse_response(x, raw, patch=patch)
    assert (err is None) == attempt["parse_ok"]
    if doc is None:
        assert not attempt["ok"]
        return dict(
            status="parse_error", exact=0, byte_exact=0, trace=None, category="parse_error"
        )
    replay = verify_locality(x, doc)
    assert replay.ok == attempt["ok"], x.id
    byte = exact_edit(x, doc)
    # Only the full-document parser strips outer newlines. Keep both scores.
    exact = byte if patch else doc == expected(x).strip("\n")
    trace = None
    category = ""
    if patch:
        assert exact == exact_patch(x, obj)
        values = [
            str(obj.get(str(i), x.verify["original_surface"]))
            for i in range(len(x.target_spans))
        ]
        goal = x.verify["rename_to"]
        if not exact:
            if attempt["ok"]:
                category = "count_pass_wrong_fill"
            elif goal in values:
                category = "some_exact"
            elif any(goal in v for v in values):
                category = "embedded_only"
            else:
                category = "absent"
        # Target lengths can change, so shift the offsets after each replacement.
        a = b = 0
        for (left, right), v in zip(sorted(x.target_spans), values):
            assert doc[b : b + left - a] == x.template[a:left]
            b += left - a + len(v)
            a = right
        assert doc[b:] == x.template[a:]
        trace = 1
    assert not exact or attempt["ok"]
    return dict(
        status="parsed", exact=int(exact), byte_exact=int(byte), trace=trace, category=category
    )


def audit(split, items, models):
    attempts = []
    summary = []
    for key, rows in models.items():
        loc = [r for i, r in rows.items() if items[i].target_spans]
        active = [r for r in loc if r["rounds"]]
        subset = []
        for r in active:
            ident = r["instance_id"]
            x = items[ident]
            for j, a in enumerate(r["rounds"], start=1):
                terminal = j == r["n_rounds"]
                if terminal:
                    assert r["success"] == a["ok"]
                row = dict(
                    split=split,
                    system=key,
                    id=ident,
                    round=j,
                    terminal=int(terminal),
                    old=int(a["ok"]),
                    raw_chars=len(a["raw"]),
                    ucr=r["details"].get("verify", {}).get("ucr")
                    if terminal and a["parse_ok"]
                    else None,
                    **score(x, key, a),
                )
                # An incompatible prefix rules out a match. A matching prefix is inconclusive.
                score_known = row["exact"] is not None
                if terminal:
                    ref = expected(x).strip("\n")
                    ref_check = verify_locality(x, ref)
                    assert ref_check.ok and ref_check.details["ucr"] == 0
                    raw = a["raw"]
                    conflict = (
                        key.startswith("ar_repair")
                        and not raw.lstrip().startswith("```")
                        and not ref.startswith(raw.strip("\n"))
                    )
                    possible = a["ok"] and row["ucr"] == 0 and not conflict
                    row["upper"] = row["exact"] if score_known else int(possible)
                    row["prefix_conflict"] = int(conflict) if not score_known else None
                else:
                    row.update(upper=None, prefix_conflict=None)
                subset.append(row)
        attempts.extend(subset)
        term = [r for r in subset if r["terminal"]]
        solved = [r for r in term if r["old"]]
        vals = [r["ucr"] for r in solved]

        def avg(values):
            return round(statistics.mean(values), 6) if values else None

        summary.append(
            dict(
                split=split,
                system=key,
                attempted=len(active),
                refused=len(loc) - len(active),
                old=len(solved),
                attempts=len(subset),
                recoverable_attempts=sum(r["exact"] is not None for r in subset),
                capped=sum(r["exact"] is None for r in term),
                parse_error=sum(r["status"] == "parse_error" for r in term),
                complete=sum(r["status"] == "parsed" for r in term),
                old_complete=sum(r["status"] == "parsed" for r in solved),
                exact_complete=sum(r["exact"] == 1 for r in term),
                byte_complete=sum(r["byte_exact"] == 1 for r in term),
                old_unknown=sum(r["exact"] is None for r in solved),
                upper=sum(r["upper"] for r in term),
                ucr_old=avg(vals),
                ucr_positive=sum(v > 0 for v in vals),
                wall=avg([r["wall_time_s"] for r in active]),
                nfe=avg([r["nfe"] for r in active]),
            )
        )
    return attempts, summary


def main():
    attempts = []
    results = []
    for split in ["dev", "held"]:
        items = instances(split)
        a, b = audit(split, items, runs(split, items))
        attempts.extend(a)
        results.extend(b)
    write("locality_rounds.csv", attempts)
    write("locality_coverage.csv", results)
    write(
        "locality_nonzero.csv", [r for r in attempts if r["terminal"] and r["old"] and r["ucr"]]
    )
    failures = [
        r
        for r in attempts
        if r["terminal"] and r["system"] == "ar_patch_chat" and not r["exact"]
    ]
    write("patch_errors.csv", failures)
    print(collections.Counter((r["split"], r["category"]) for r in failures))


if __name__ == "__main__":
    main()
