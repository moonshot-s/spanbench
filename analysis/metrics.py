"""Compute paired differences, coverage, failure counts and costs from model runs."""

import collections
import csv
import math
import statistics as st
import numpy as np
from common import instances, runs, write, OUT, check_inputs
from audit import main as audit

SEED = 20260826
B = 20000


def stats(items, ids, values):
    """Resample source tags, retaining all rows and paired differences."""
    clusters = collections.defaultdict(list)
    for i, v in zip(ids, values, strict=True):
        clusters[items[i].meta["source"]].append(int(v))
    sums = np.array([sum(clusters[k]) for k in sorted(clusters)])
    sizes = np.array([len(clusters[k]) for k in sorted(clusters)])
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(B // 1000):
        sel = rng.integers(len(sums), size=(1000, len(sums)))
        draws.extend(sums[sel].sum(1) / sizes[sel].sum(1))
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return dict(
        n=len(ids),
        sources=len(sums),
        pct=round(st.mean(values) * 100, 4),
        lo=round(lo * 100, 4),
        hi=round(hi * 100, 4),
    )


def mcnemar(b, c):
    """Return the two-sided exact p-value for the two discordant counts."""
    m = b + c
    return min(1.0, 2 * sum(math.comb(m, i) for i in range(min(b, c) + 1)) / 2**m)


def signflip(items, ids, diffs):
    """Compute a two-sided sign test by flipping all differences from a source together."""
    weights = collections.Counter()
    for i, v in zip(ids, diffs, strict=True):
        weights[items[i].meta["source"]] += v
    mass = {0: 1}
    for w in weights.values():
        if w:
            nxt = collections.Counter()
            for j, v in mass.items():
                nxt[j + w] += v
                nxt[j - w] += v
            mass = nxt
    return sum(v for j, v in mass.items() if abs(j) >= abs(sum(diffs))) / sum(mass.values())


def holm(rows):
    """Adjust the p-values within this family of comparisons in place."""
    prev = 0
    for j, row in enumerate(sorted(rows, key=lambda d: d["flip"])):
        prev = max(prev, min(1, (len(rows) - j) * row["flip"]))
        row["holm"] = prev


def failure(reasons):
    """Choose the primary failure category in the same order as the verifier."""
    text = " ".join(reasons)
    if "empty text" in text:
        return "empty"
    invalid = ("valid Python identifier", "reserved Python keyword", "required form")
    if any(message in text for message in invalid):
        return "invalid"
    if "distinct values" in text:
        return "disagree"
    if "does not parse" in text:
        return "syntax"
    if "tests failed" in text:
        return "tests"
    return "other"


def main():
    check_inputs()
    audit()
    overall, paired = [], []
    grid, strata = [], []
    errors, matches, transitions = [], [], []
    srcs = []
    observations = []
    with (OUT / "locality_rounds.csv").open() as f:
        edits = list(csv.DictReader(f))
    for split in ["dev", "held"]:
        items = instances(split)
        srcs.append({x.meta["source"] for x in items.values()})
        models = runs(split, items)
        allids = list(items)
        gaps = [i for i, x in items.items() if not x.target_spans]
        loc = [i for i, x in items.items() if x.target_spans]

        def get(key, i):
            if key == "patch_exact":
                return exact[i]
            if key == "best3":
                return max(models[t][i]["success"] for t in rep)
            if key in ("base_joint", "chat_joint", "fim_first", "revise_first"):
                m = dict(
                    base_joint="ar_repair",
                    chat_joint="ar_repair_chat",
                    fim_first="fim_blank",
                    revise_first="dllm_revise",
                )[key]
                return models[m][i]["rounds"][0]["ok"]
            return models[key][i]["success"]

        exact = {
            r["id"]: int(r["exact"])
            for r in edits
            if r["split"] == split and r["terminal"] == "1" and r["system"] == "ar_patch_chat"
        }
        assert set(exact) == set(loc)
        rep = ["dreamcoder", "dreamcoder_r2", "dreamcoder_r3"]

        def cost(key, i):
            if key == "best3":
                costs = []
                for k in rep:
                    costs.append(cost(k, i))
                    if get(k, i):
                        break
                return tuple(map(sum, zip(*costs)))
            if key in ("base_joint", "chat_joint", "fim_first", "revise_first"):
                m = dict(
                    base_joint="ar_repair",
                    chat_joint="ar_repair_chat",
                    fim_first="fim_blank",
                    revise_first="dllm_revise",
                )[key]
                a = models[m][i]["rounds"][0]
                return a["wall_s"], a["nfe"], None
            r = models[key][i]
            t = r["details"]["meter"]
            fw = (
                None
                if key in ("dllm_revise", "dreamon")
                else (
                    r["nfe"] * t["prompt_tokens"]
                    if key.startswith(("dreamcoder", "window_"))
                    else t["prompt_tokens"] + t["new_tokens"]
                )
            )
            return r["wall_time_s"], r["nfe"], fw

        for i, x in items.items():
            for key, rows in models.items():
                if i not in rows or not rows[i]["rounds"]:
                    continue
                r = rows[i]
                # Each separate call parses one name. Only the final check scores the whole
                # program.
                separate = key.startswith("ar_seq")
                a = r["rounds"][0]
                wall, nfe, positions = cost(key, i)
                observations.append(
                    dict(
                        split=split,
                        id=i,
                        source=x.meta["source"],
                        kind=x.verify["kind"],
                        k=x.meta["k"],
                        view=x.meta["view"],
                        region=x.meta["regime"],
                        system=key,
                        first_success=None if separate else int(a["ok"]),
                        terminal_success=int(r["success"]),
                        first_seconds=None if separate else a["wall_s"],
                        first_nfe=None if separate else a["nfe"],
                        seconds=wall,
                        nfe=nfe,
                        positions=positions,
                    )
                )
        if split == "held":
            assert all(get("fim_first", i) == get("fim_blank", i) for i in gaps)
        systems = [
            "fim_first" if split == "held" else "fim_blank",
            "dreamcoder",
            "chat_joint",
            "ar_repair_chat",
            "dllm_revise",
        ]
        if split == "dev":
            systems += [
                "ar_seq",
                "ar_seq_chat",
                "base_joint",
                "ar_repair",
                "ar_repair_instruct",
                "best3",
                "fim_marker",
            ]
        for pop, ids in [("infill", gaps), ("all", allids)]:
            for key in systems:
                if pop == "all" and key.startswith(("fim", "ar_seq")):
                    continue
                scores = [get(key, i) for i in ids]
                wall, nfe, tf = zip(*(cost(key, i) for i in ids))
                overall.append(
                    dict(
                        split=split,
                        pop=pop,
                        system=key,
                        solved=sum(scores),
                        **stats(items, ids, scores),
                        seconds=round(st.mean(wall), 5),
                        nfe=round(st.mean(nfe), 4),
                        positions=round(st.mean(tf), 2) if tf[0] is not None else None,
                    )
                )

        def compare(name, ids, L, R):
            d = [int(get(L, i)) - int(get(R, i)) for i in ids]
            b, c = d.count(1), d.count(-1)
            paired.append(
                dict(
                    split=split,
                    name=name,
                    left=L,
                    right=R,
                    wins=b,
                    losses=c,
                    **stats(items, ids, d),
                    mcnemar=mcnemar(b, c),
                    flip=signflip(items, ids, d),
                    holm=None,
                )
            )

        def same(k, v="F-S"):
            return [
                i
                for i, x in items.items()
                if x.verify["kind"] == "code" and x.meta["view"] == v and x.meta["k"] == k
            ]

        if split == "dev":
            for k in (1, 2, 4, 8):
                compare(f"base_k{k}", same(k), "base_joint", "ar_seq")
            holm(paired[:4])
            compare("chat_k8", same(8), "chat_joint", "ar_seq_chat")
            structural = [i for i in gaps if items[i].verify["kind"] == "code_structural"]
            compare("signature_fim_vs_diffusion", structural, "fim_first", "dreamcoder")
        compare("highest", same(8 if split == "dev" else 4), "dreamcoder", "fim_first")
        compare("archival", loc, "window_targets", "ar_patch_chat")
        compare("sensitivity_only", loc, "window_targets", "patch_exact")
        order = [
            "fim_first",
            "fim_marker",
            "ar_seq",
            "base_joint",
            "ar_seq_chat",
            "chat_joint",
            "ar_repair_chat",
            "dreamcoder",
            "best3",
            "dllm_revise",
            "dreamon",
        ]
        for kind in ("code", "code_structural", "prose_consistency", "locality"):
            for view in ["F-S", "F-T", None]:
                for k in range(1, 9):
                    ids = [
                        i
                        for i, x in items.items()
                        if (x.verify["kind"], x.meta["view"], x.meta["k"]) == (kind, view, k)
                    ]
                    if not ids:
                        continue
                    for region in ("all", "near", "mid", "far"):
                        sub = (
                            ids
                            if region == "all"
                            else [i for i in ids if items[i].meta["regime"] == region]
                        )
                        if not sub:
                            continue
                        rec = dict(
                            split=split,
                            kind=kind,
                            view=view,
                            k=k,
                            region=region,
                            n=len(sub),
                            sources=len({items[i].meta["source"] for i in sub}),
                        )
                        for key in order:
                            if (
                                (
                                    split == "held"
                                    and key
                                    not in [
                                        "fim_first",
                                        "chat_joint",
                                        "ar_repair_chat",
                                        "dreamcoder",
                                        "dllm_revise",
                                    ]
                                )
                                or (kind == "locality" and key.startswith(("fim", "ar_seq")))
                                or (
                                    key == "dreamon"
                                    and not all(models[key][i]["rounds"] for i in sub)
                                )
                            ):
                                rec[key] = None
                            else:
                                rec[key] = sum(get(key, i) for i in sub)
                        (grid if region == "all" else strata).append(rec)
        if split == "dev":
            for k in (1, 2, 4, 8):
                sides = [
                    {(items[i].template, items[i].verify["tests"]): i for i in same(k, v)}
                    for v in ("F-S", "F-T")
                ]
                a, b = sides
                common = a.keys() & b.keys()
                for key in ("dreamcoder", "fim_first", "base_joint", "ar_seq"):
                    pairs = [(get(key, a[i]), get(key, b[i])) for i in common]
                    matches.append(
                        dict(
                            k=k,
                            system=key,
                            n=len(common),
                            fs=sum(fs for fs, _ in pairs),
                            ft=sum(ft for _, ft in pairs),
                            fs_only=pairs.count((True, False)),
                            ft_only=pairs.count((False, True)),
                        )
                    )
            for key in ("fim_blank", "ar_seq", "ar_repair", "ar_repair_chat"):
                for cell, ids in [
                    ("code8", same(8)),
                    (
                        "prose3plus",
                        [
                            i
                            for i in gaps
                            if items[i].verify["kind"] == "prose_consistency"
                            and items[i].meta["view"] == "F-S"
                            and items[i].meta["k"] >= 3
                        ],
                    ),
                ]:
                    for i in ids:
                        r = models[key][i]
                        joint = key.startswith("ar_repair")
                        a = r["rounds"][0]
                        reasons = a["reasons"] if joint else r["final_reasons"]
                        passed = a["ok"] if joint else r["success"]
                        errors.append(
                            dict(
                                system=key,
                                cell=cell,
                                id=i,
                                failed=int(not passed),
                                any_parse_error=int(
                                    not a["parse_ok"]
                                    if joint
                                    else any(not t["parse_ok"] for t in r["rounds"])
                                ),
                                any_disagreement=int("distinct values" in " ".join(reasons)),
                                category="pass" if passed else failure(reasons),
                            )
                        )
            print(
                "3 runs same outcome", sum(len({get(k, i) for k in rep}) == 1 for i in allids)
            )
            print(
                "diagnostics",
                collections.Counter((e["cell"], e["system"], e["category"]) for e in errors),
            )
        counts = collections.Counter(
            (
                int(get("dreamcoder", i)),
                int(get("revise_first", i)),
                int(get("dllm_revise", i)),
                models["dllm_revise"][i]["n_rounds"],
            )
            for i in allids
        )
        transitions.extend(
            dict(
                split=split,
                independent=k[0],
                revision_first=k[1],
                revision_final=k[2],
                attempts=k[3],
                n=n,
            )
            for k, n in sorted(counts.items())
        )
    assert not srcs[0] & srcs[1]
    write("observations.csv", observations)
    for name, rows in [
        ("performance", overall),
        ("contrasts", paired),
        ("grid", grid),
        ("strata", strata),
        ("errors", errors),
        ("matched_views", matches),
        ("revision", transitions),
    ]:
        write(name + ".csv", rows)


if __name__ == "__main__":
    main()
