"""Check the published counts and paired comparisons using the CSV files."""

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

TABLES = Path(__file__).resolve().parent
if (
    not (TABLES / "observations.csv").is_file()
    and (TABLES.parent / "results" / "observations.csv").is_file()
):
    TABLES = TABLES.parent / "results"


def read(name):
    with (TABLES / f"{name}.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def by_id(rows):
    index = {r["id"]: r for r in rows}
    assert len(index) == len(rows)
    return index


def exact_mcnemar(left_only, right_only):
    n = left_only + right_only
    tail = sum(math.comb(n, i) for i in range(min(left_only, right_only) + 1))
    return min(1.0, 2 * tail / 2**n)


def check_renames():
    """Compare complete patches with the range of possible rewrite scores."""
    edits = read("locality_rounds")
    assert len(edits) == 3050
    for split, n, exact_patches, lower, upper, original_passes in [
        ("dev", 132, 100, 5, 61, 118),
        ("held", 102, 86, 4, 53, 95),
    ]:

        def terminal(key, split=split):
            return by_id(
                [
                    r
                    for r in edits
                    if r["split"] == split and r["system"] == key and r["terminal"] == "1"
                ]
            )

        patches = terminal("ar_patch_chat")
        rewrites = terminal("ar_repair_chat")
        targets = terminal("window_targets")
        assert patches.keys() == rewrites.keys() == targets.keys() and len(patches) == n
        assert sum(int(r["exact"]) for r in patches.values()) == exact_patches
        assert sum(r["exact"] == "1" for r in rewrites.values()) == lower
        assert sum(r["old"] == "1" for r in targets.values()) == original_passes and all(
            r["exact"] == "" for r in targets.values()
        )
        possible = sum(
            r["old"] == "1"
            and float(r["ucr"]) == 0
            and r["prefix_conflict"] != "1"
            and r["exact"] != "0"
            for r in rewrites.values()
        )
        assert possible == upper < exact_patches
        print(
            split,
            "exact patches",
            exact_patches,
            "rewrite range",
            lower,
            upper,
            "target-only passes under the original rule",
            original_passes,
        )


def check_eight_gaps(rows):
    """Compare the first, separate and joint answers on the same programs."""

    def base(system):
        return by_id(
            [
                r
                for r in rows
                if r["system"] == system
                and r["split"] == "dev"
                and r["kind"] == "code"
                and r["view"] == "F-S"
                and r["k"] == "8"
            ]
        )

    separate = base("ar_seq")
    joint = base("ar_repair")
    assert len(separate) == 29 and separate.keys() == joint.keys()
    difference_counts = Counter(
        int(joint[i]["first_success"]) - int(separate[i]["terminal_success"]) for i in separate
    )
    assert difference_counts[1] == 16 and difference_counts[-1] == 1
    assert sum(int(r["first_success"]) for r in joint.values()) == 21
    assert sum(int(r["terminal_success"]) for r in separate.values()) == 6
    print(
        "Joint only",
        difference_counts[1],
        "sequential only",
        difference_counts[-1],
        "exact p",
        exact_mcnemar(difference_counts[1], difference_counts[-1]),
    )
    copied = by_id([r for r in read("propagate") if r["system"] == "ar_seq" and r["k"] == "8"])
    assert (
        copied.keys() == separate.keys()
        and sum(int(r["propagate"]) for r in copied.values()) == 25
    )
    joint_and_copy = Counter(
        (int(joint[i]["first_success"]), int(copied[i]["propagate"])) for i in joint
    )
    assert joint_and_copy == {(1, 1): 21, (0, 1): 4, (0, 0): 4}
    p_copy = exact_mcnemar(joint_and_copy[0, 1], joint_and_copy[1, 0])
    assert p_copy == 0.125
    assert all(r["first_valid"] == "1" for r in copied.values())
    assert all(separate[i]["terminal_success"] == r["sequential"] for i, r in copied.items())
    assert sum(r["propagate"] == "1" and r["sequential"] == "0" for r in copied.values()) == 19
    lengths = by_id(read("first_name_lengths"))
    assert lengths.keys() == copied.keys() and all(r["hint"] == "3" for r in lengths.values())
    counts = Counter(int(r["isolated_tokens"]) for r in lengths.values())
    assert counts == {1: 19, 2: 7, 3: 3}
    print(
        "Copy versus joint, exact p", p_copy, "names shorter than hint", counts[1] + counts[2]
    )


def check_task_totals(rows):
    """Count infilling successes by split and method, excluding renames."""
    tests = [r for r in read("probes") if r["probe"] == "repeat"]
    assert len(tests) == 1662 and all(r["accepted"] == "1" for r in tests)
    for split, n, counts in [
        ("dev", 1000, [407, 508, 668, 846]),
        ("held", 755, [376, 394, 524, 682]),
    ]:
        for (sys, field), count in zip(
            [
                ("fim_blank", "first_success"),
                ("dreamcoder", "terminal_success"),
                ("ar_repair_chat", "first_success"),
                ("ar_repair_chat", "terminal_success"),
            ],
            counts,
        ):
            sub = [
                r
                for r in rows
                if r["split"] == split and r["system"] == sys and r["kind"] != "locality"
            ]
            assert len(sub) == n and sum(int(r[field]) for r in sub) == count
    print("Headline table checks passed.")


def budget_groups():
    """Check how many attempts each method used and return grouped outcomes."""

    rows = read("budget_rows")
    observed = {(r["split"], r["system"], r["id"]): r for r in read("observations")}
    assert len(rows) == 9656
    cells = defaultdict(dict)
    for r in rows:
        split, system, i = r["split"], r["system"], r["id"]
        observed_row = observed[split, system, i]
        assert all(r[k] == observed_row[k] for k in ("source", "kind", "view", "k", "region"))
        first_pass, attempts = int(r["first_pass"]), int(r["attempts"])
        assert 1 <= attempts <= 4 and (first_pass == 0 or first_pass == attempts)
        assert int(first_pass == 1) == int(
            observed_row["terminal_success" if system == "ar_seq" else "first_success"]
        )
        if r["policy"] == "native":
            assert int(first_pass > 0) == int(observed_row["terminal_success"]) and (
                first_pass > 0 or attempts == 4
            )
        else:
            assert r["kind"] in ("code", "prose_consistency")
        for cell in ["all", r["kind"]] + (
            [r["view"] + r["k"]] if r["kind"] == "code" and r["k"] in ("4", "8") else []
        ):
            group = cells[split, r["policy"], cell, system]
            assert i not in group
            group[i] = r

    def by_budget(g):
        return tuple(
            sum(0 < int(r["first_pass"]) <= b for r in g.values()) for b in range(1, 5)
        )

    totals = read("budget_totals")
    assert len(totals) == len(cells) == 74
    for row in totals:
        g = cells[row["split"], row["policy"], row["cell"], row["system"]]
        assert len(g) == int(row["n"]) and len({r["source"] for r in g.values()}) == int(
            row["sources"]
        )
        assert by_budget(g) == tuple(int(row["b" + str(b)]) for b in range(1, 5))
        assert sum(int(r["attempts"]) for r in g.values()) == int(row["attempts"])
    for cell, expected in [
        ("F-S8", [(6, 25, 26, 26), (21, 24, 24, 24), (21, 22, 23, 23)]),
        ("F-T8", [(6, 25, 26, 26), (22, 24, 24, 24), (29, 29, 29, 29)]),
    ]:
        for key, want in zip(["ar_seq", "ar_repair", "dreamcoder"], expected):
            assert by_budget(cells["dev", "common", cell, key]) == want
    return cells


def check_paired_budgets(cells):
    """Match the same program across edits, mask lengths and attempt limits."""
    nested = read("nested")
    assert len(nested) == 174
    index = {r["id"]: r["pair"] for r in nested}
    for row in nested:
        first, ends, four_sites, all_sites = [
            int(row[k]) for k in ("first", "ends", "four_of_15", "full")
        ]
        assert 15 * first >= 15 * ends >= four_sites >= 15 * all_sites
        assert all_sites == int(
            cells["dev", "common", row["view"] + "8", row["system"]][row["id"]]["first_pass"]
            == "1"
        )
    for row in read("budget_pairs"):

        def scores(cell, system, row=row):
            g = cells[row["split"], row["policy"], cell, system]
            return {i: int(0 < int(r["first_pass"]) <= int(row["cap"])) for i, r in g.items()}

        def gap(view, row=row, scores=scores):
            q = scores(view + "8", "ar_repair")
            d = scores(view + "8", "dreamcoder" if row["policy"] == "common" else "dllm_revise")
            return {index[i]: q[i] - d[i] for i in q}

        if row["cell"] == "k8_change":
            left, right = gap("F-T"), gap("F-S")
        else:
            left, right = (
                scores(row["cell"], row["system"]),
                scores(row["cell"], row["ref"]),
            )
        assert left.keys() == right.keys() and len(left) == int(row["n"])
        assert [sum(left.values()), sum(right.values())] == [
            int(row["left_total"]),
            int(row["right_total"]),
        ]
        diff = [left[i] - right[i] for i in left]
        assert sum(v > 0 for v in diff) == int(row["positive"]) and sum(
            v < 0 for v in diff
        ) == int(row["negative"])
        assert abs(100 * sum(diff) / len(diff) - float(row["delta_pp"])) < 0.00006
    adj = {r["cell"]: float(r["holm"]) for r in read("budget_pairs") if r["holm"]}
    assert adj == {"F-S8": 1.0, "F-T8": 0.125}


def check_inputs():
    """Check suffix syntax and prompts with a supplied target name."""
    first = [r for r in read("suffix_syntax") if r["step"] == "1" and r["k"] == "8"]
    assert len(first) == 29 and [
        sum(int(r[k]) for r in first) for k in ("blank", "marker", "placeholder")
    ] == [13, 0, 29]
    prompts = read("nested_inputs")
    assert len(prompts) == 116 and all(
        r["positive"] == "1" and r["wrong_accepted"] == "0" for r in prompts
    )
    assert len({r["parent"] for r in prompts}) == 29
    for parent in {r["parent"] for r in prompts}:
        g = [r for r in prompts if r["parent"] == parent]
        assert [r["k"] for r in g] == ["1", "2", "4", "8"] and len(
            {r["target"] for r in g}
        ) == 1
        assert len({r["extent"] for r in g[1:]}) == 1
    print("Attempt limits, paired outcomes, nested cases and syntax checks passed.")


def canvas_checks():
    """Compare the two mask allocations on matched programs."""
    rows = read("canvas_pairs")
    totals = read("canvas_summary")
    observed = {
        (r["split"], r["id"], r["system"]): r
        for r in read("observations")
        if r["system"].startswith("dreamcoder")
    }
    assert len(rows) == 369 and len(totals) == 7
    for side in ("fs", "ft"):
        assert len({(r["split"], r[side + "_id"]) for r in rows}) == len(rows)
        for r in rows:
            for suffix in ("", "_r2", "_r3") if r["split"] == "dev" else ("",):
                audit = observed[r["split"], r[side + "_id"], "dreamcoder" + suffix]
                assert audit["source"] == r["source"] and audit["k"] == r["k"]
                assert audit["terminal_success"] == r[side + suffix]
                assert audit["view"] == {"fs": "F-S", "ft": "F-T"}[side]
    assert {(r["split"], r["k"]) for r in totals} == {(r["split"], r["k"]) for r in rows}
    for rec in totals:
        selected = [r for r in rows if r["split"] == rec["split"] and r["k"] == rec["k"]]
        assert len(selected) == int(rec["n"])
        assert int(rec["ft_slots"]) * int(rec["k"]) == 8 and rec["fs_slots"] == "3"
        for side in ("fs", "ft"):
            assert sum(int(r[side]) for r in selected) == int(rec[side])
            assert sum(
                r[side] == "1" and r["ft" if side == "fs" else "fs"] == "0" for r in selected
            ) == int(rec[side + "_only"])
        weights = Counter()
        for r in selected:
            weights[r["source"]] += int(r["ft"]) - int(r["fs"])
        assert len(weights) == int(rec["sources"])
        assert abs(float(rec["pct"]) - 100 * sum(weights.values()) / len(selected)) < 0.000051
        mass = Counter({0: 1})
        for weight in weights.values():
            mass = Counter({v + weight: n for v, n in mass.items()}) + Counter(
                {v - weight: n for v, n in mass.items()}
            )
        tail = sum(n for v, n in mass.items() if abs(v) >= abs(sum(weights.values()))) / sum(
            mass.values()
        )
        assert math.isclose(tail, float(rec["flip"]))
    prev = 0
    for j, rec in enumerate(sorted(totals, key=lambda t: float(t["flip"]))):
        prev = max(prev, min(1, (len(totals) - j) * float(rec["flip"])))
        assert math.isclose(prev, float(rec["holm"]))
    one = [r for r in rows if r["split"] == "dev" and r["k"] == "1"]
    assert len(one) == 35 and sum(int(r["fs"]) for r in one) == 21
    assert all(r["ft"] == "0" and r["ft_invalid"] == "1" for r in one)
    eight = [r for r in rows if r["k"] == "8"]
    assert len(eight) == 29 and all(r["split"] == "dev" and r["ft"] == "1" for r in eight)
    assert all(r[v] == r[v + "_r2"] == r[v + "_r3"] for r in eight for v in ["fs", "ft"])
    assert Counter((r["fs_invalid"], r["fs_disagree"]) for r in eight if r["fs"] == "0") == {
        ("1", "0"): 5,
        ("1", "1"): 2,
        ("0", "1"): 1,
    }
    assert [(r["fs_example"], r["ft_example"]) for r in eight if r["fs_example"]] == [
        ("2D_list", "triangle")
    ]
    failed = {r["fs_id"]: r for r in eight if r["fs"] == "0"}
    replay = by_id(
        [
            r
            for r in read("budget_rows")
            if r["system"] == "dreamcoder"
            and r["policy"] == "common"
            and r["split"] == "dev"
            and r["id"] in failed
        ]
    )
    assert replay.keys() == failed.keys()
    fixed = [replay[i] for i, r in failed.items() if r["fs_disagree"] == "0"]
    choices = [replay[i] for i, r in failed.items() if r["fs_disagree"] == "1"]
    assert len(fixed) == 5 and all(
        r["attempts"] == "1" and r["first_pass"] == "0" for r in fixed
    )
    assert len(choices) == 3 and sum(int(r["first_pass"]) > 1 for r in choices) == 2
    print("Matched diffusion results, diagnostics, repeats and source sign tests passed.")


def structure_checks():
    """Check the paired results for signatures and calls."""
    # Compare the first answers before any retries.
    keys = ("fim_blank", "dreamcoder", "ar_repair", "ar_repair_chat")
    rows = [
        r
        for r in read("observations")
        if r["split"] == "dev" and r["kind"] == "code_structural"
    ]
    groups = [by_id([r for r in rows if r["system"] == key]) for key in keys]
    fim, dream = groups[:2]
    assert len(fim) == 89 and all(g.keys() == fim.keys() for g in groups)
    assert all(
        (g[i]["source"], g[i]["view"], g[i]["k"]) == (r["source"], r["view"], r["k"])
        for g in groups
        for i, r in fim.items()
    )

    def passed(g, i):
        return int(g[i]["first_success"])

    assert [sum(passed(g, i) for i in g) for g in groups] == [46, 42, 13, 45]
    for view, k, n, a, b in [
        ("F-S", "2", 42, 24, 20),
        ("F-T", "2", 39, 21, 15),
        ("F-S", "4", 8, 1, 7),
    ]:
        ids = [i for i, r in fim.items() if (r["view"], r["k"]) == (view, k)]
        assert len(ids) == n
        assert [sum(passed(g, i) for i in ids) for g in (fim, dream)] == [a, b]
    diff = [passed(fim, i) - passed(dream, i) for i in fim]
    (rec,) = [r for r in read("contrasts") if r["name"] == "signature_fim_vs_diffusion"]
    assert rec["split"] == "dev" and rec["left"] == "fim_first" and rec["right"] == "dreamcoder"
    assert int(rec["sources"]) == len({r["source"] for r in fim.values()}) == 46
    assert int(rec["n"]) == len(diff)
    assert int(rec["wins"]) == diff.count(1) == 22
    assert int(rec["losses"]) == diff.count(-1) == 18
    assert abs(float(rec["pct"]) - 100 * sum(diff) / len(diff)) < 0.00005
    assert [round(float(rec[k]), 1) for k in ("pct", "lo", "hi")] == [4.5, -14.0, 22.1]
    print("Signature and call comparisons passed on all 89 paired cases.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without -O so all table checks are enabled.")
    observations = read("observations")
    check_renames()
    check_eight_gaps(observations)
    check_task_totals(observations)
    check_paired_budgets(budget_groups())
    check_inputs()
    structure_checks()
    canvas_checks()
