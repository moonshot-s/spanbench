"""Bootstrap paired differences in success rates by resampling sources."""

import csv
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
from common import OUT, write
from metrics import holm, signflip


def load(name):
    with (OUT / (name + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def groups(r):
    yield "all"
    yield r["kind"]
    if r["kind"] == "code" and r["k"] in ("4", "8"):
        yield r["view"] + r["k"]


def summarize():
    cells = defaultdict(dict)
    for r in load("budget_rows"):
        for cell in groups(r):
            key = r["split"], r["policy"], cell, r["system"]
            assert r["id"] not in cells[key]
            cells[key][r["id"]] = r
    rows = []
    contrasts = []

    def compare(label, left, right, source):
        ids = sorted(source)
        tags = sorted(set(source.values()))
        loc = {tag: j for j, tag in enumerate(tags)}
        ix = np.array([loc[source[i]] for i in ids])
        vals = np.array([left[i] - right[i] for i in ids])
        sizes = np.bincount(ix)
        sums = np.bincount(ix, weights=vals)
        rng = np.random.default_rng(20260826)
        batches = []
        for _ in range(20):
            sel = rng.integers(len(tags), size=(1000, len(tags)))
            batches.append(sums[sel].sum(1) / sizes[sel].sum(1))
        lo, hi = 100 * np.quantile(np.concatenate(batches), [0.025, 0.975])
        # Test joint Qwen against Dream-Coder at the final attempt limit for each mask length.
        test = (
            label["policy"] == "common"
            and label["system"] == "ar_repair"
            and label["cell"] in ("F-S8", "F-T8")
            and label["cap"] == 4
        )
        flip = (
            signflip(
                {i: SimpleNamespace(meta={"source": source[i]}) for i in ids},
                ids,
                vals.tolist(),
            )
            if test
            else None
        )
        contrasts.append(
            dict(
                **label,
                flip=flip,
                holm=None,
                n=len(ids),
                sources=len(tags),
                left_total=sum(left.values()),
                right_total=sum(right.values()),
                positive=int(sum(vals > 0)),
                negative=int(sum(vals < 0)),
                delta_pp=round(100 * vals.mean(), 4),
                lo=round(lo, 4),
                hi=round(hi, 4),
            )
        )

    def solved(g, b):
        return {i: int(0 < int(r["first_pass"]) <= b) for i, r in g.items()}

    for (split, policy, cell, system), g in sorted(cells.items()):
        label = {"split": split, "policy": policy, "cell": cell, "system": system}
        src = {i: r["source"] for i, r in g.items()}
        totals = {f"b{b}": sum(solved(g, b).values()) for b in range(1, 5)}
        rows.append(
            dict(
                **label,
                n=len(g),
                sources=len(set(src.values())),
                **totals,
                attempts=sum(int(r["attempts"]) for r in g.values()),
            )
        )
        if system.startswith("ar_"):
            dk = "dreamcoder" if policy == "common" else "dllm_revise"
            other = cells[split, policy, cell, dk]
            assert g.keys() == other.keys() and all(src[i] == other[i]["source"] for i in g)
            for b in (1, 4):
                compare(dict(**label, ref=dk, cap=b), solved(g, b), solved(other, b), src)
    nested = load("nested")
    mapping = {r["id"]: r["pair"] for r in nested}
    for policy in ["common", "native"]:
        for b in (1, 4):

            def aligned(view, key, policy=policy, b=b):
                g = cells["dev", policy, view + "8", key]
                return {mapping[i]: v for i, v in solved(g, b).items()}

            def gap(view, policy=policy, aligned=aligned):
                q = aligned(view, "ar_repair")
                d = aligned(view, "dreamcoder" if policy == "common" else "dllm_revise")
                return {i: q[i] - d[i] for i in q}

            src = {r["pair"]: r["source"] for r in nested}
            compare(
                {
                    "split": "dev",
                    "policy": policy,
                    "cell": "k8_change",
                    "system": "QminusD_FT",
                    "ref": "QminusD_FS",
                    "cap": b,
                },
                gap("F-T"),
                gap("F-S"),
                src,
            )
    family = [r for r in contrasts if r["flip"] is not None]
    assert len(family) == 2
    holm(family)
    write("budget_totals.csv", rows)
    write("budget_pairs.csv", contrasts)


if __name__ == "__main__":
    summarize()
