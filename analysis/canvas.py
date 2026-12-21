"""Match Dream-Coder runs on the same Python template and tests."""

from collections import Counter
import re
from common import OUT, ROOT, digest, instances, runs, write
from metrics import stats, signflip, holm

EXAMPLE = "CC-k8-far-left_rotate-283004"


def example_values(template, raw):
    # Require the exact unmasked context on both sides of every hole.
    parts = re.split(r"<HOLE_\d+>", template)
    assert len(parts) == 9
    pattern = (
        r"([^\n]{1,48}?)".join(re.escape(p) for p in parts[:-1])
        + r"([^\n]{1,48}?)"
        + re.escape(parts[-1][:33])
    )
    match = re.match(pattern, raw)
    assert match
    names = [v.strip() for v in match.groups()]
    assert len(names) == 8 and len(set(names)) == 1
    return names[0]


def main():
    for line in (OUT / "inputs.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if "dreamcoder" in name:
            assert digest(ROOT / name) == expected
    details, summary = [], []
    for split in ("dev", "held"):
        items = instances(split)
        models = runs(split, items)
        for k in (1, 2, 4, 8):
            sides = []
            for view, slots in [("F-S", 3), ("F-T", 8 // k)]:
                side = {}
                for i, x in items.items():
                    if (x.verify["kind"], x.meta["view"], x.meta["k"]) != ("code", view, k):
                        continue
                    key = (x.template, x.verify["tests"])
                    assert key not in side and x.meta["canvas_tokens"] == [slots] * k
                    side[key] = i
                sides.append(side)
            fs, ft = sides
            pairs = []
            for key in sorted(fs.keys() & ft.keys()):
                a, b = fs[key], ft[key]
                assert items[a].meta["source"] == items[b].meta["source"]
                row = dict(split=split, k=k, source=items[a].meta["source"], fs_id=a, ft_id=b)
                for label, i in [("fs", a), ("ft", b)]:
                    log = models["dreamcoder"][i]
                    assert log["n_rounds"] == 1 and log["nfe"] == 64
                    # Equality is checked first even when the log caps the reasons.
                    if k == 8:
                        assert items[i].constraints == [
                            {"type": rule, "holes": list(range(k))}
                            for rule in ("equal", "python_identifier")
                        ]
                    reasons = " ".join(log["final_reasons"])
                    row[label] = int(log["success"])
                    row[label + "_invalid"] = int(
                        "valid Python identifier" in reasons
                        or "reserved Python keyword" in reasons
                    )
                    row[label + "_disagree"] = int("distinct values" in reasons)
                    row[label + "_example"] = (
                        example_values(key[0], log["rounds"][0]["raw"]) if a == EXAMPLE else ""
                    )
                    for rep in ("r2", "r3"):
                        row[label + "_" + rep] = (
                            int(models["dreamcoder_" + rep][i]["success"])
                            if split == "dev"
                            else ""
                        )
                pairs.append(row)
            if not pairs:
                assert split == "held" and k == 8
                continue
            details.extend(pairs)
            diff = [p["ft"] - p["fs"] for p in pairs]
            ids = [p["fs_id"] for p in pairs]
            record = dict(
                split=split,
                k=k,
                fs_slots=3,
                ft_slots=8 // k,
                fs=sum(p["fs"] for p in pairs),
                ft=sum(p["ft"] for p in pairs),
                fs_only=diff.count(-1),
                ft_only=diff.count(1),
                flip=signflip(items, ids, diff),
                **stats(items, ids, diff),
            )
            summary.append(record)
    holm(summary)
    write("canvas_pairs.csv", details)
    write("canvas_summary.csv", summary)
    main_cell = [p for p in details if p["k"] == 8]
    print(
        "Three-slot outcomes (success, invalid identifier, disagreement)",
        Counter((r["fs"], r["fs_invalid"], r["fs_disagree"]) for r in main_cell),
    )
    print(
        "Pairs with same outcome at both allocations across repeats",
        sum(all(p[s] == p[s + "_r2"] == p[s + "_r3"] for s in ("fs", "ft")) for p in main_cell),
    )
    print("Paired rows", len(details))


if __name__ == "__main__":
    main()
