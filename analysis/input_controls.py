"""Check partially filled prompts and construct tasks with a supplied target name."""

import os
import re
import tempfile
import warnings

from common import HERE, instances, write
from spanbench.generation.schema import Instance, marker, substitute, write_jsonl
from spanbench.runners.fim import build_fim_prompt, hole_layout
from spanbench.verifiers import verify


def render(x, j, prior, mode):
    """Use distinct placeholders so the suffix does not reveal which names must match."""
    layout = hole_layout(x.template, x.holes)
    start, end, _ = layout[j]
    prefix = x.template[:start]
    for _, _, h in layout[:j]:
        prefix = prefix.replace(marker(h), prior[str(h)])
    suffix = x.template[end:]
    for _, _, h in layout[j + 1 :]:
        display = {"blank": "", "marker": marker(h), "placeholder": f"SpanTmp{h}"}[mode]
        suffix = suffix.replace(marker(h), display)
    return build_fim_prompt(prefix, suffix), prefix, suffix


def compiles(text):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            compile(text, "<probe>", "exec")
        except SyntaxError:
            return 0
        return 1


def diagnostic(items):
    rows = []
    for i, x in items.items():
        if x.verify["kind"] != "code" or x.meta["view"] != "F-S":
            continue
        k = x.meta["k"]
        assert "SpanTmp" not in x.template
        for j in range(k):
            row = {"id": i, "k": k, "step": j + 1, "remaining": k - j - 1}
            for mode in ("blank", "marker", "placeholder"):
                _, pre, suf = render(
                    x,
                    j,
                    dict.fromkeys([str(h["id"]) for h in x.holes], "SpanName"),
                    mode,
                )
                row[mode] = compiles(pre + "SpanName" + suf)
            rows.append(row)
    write("suffix_syntax.csv", rows)
    for k in (1, 2, 4, 8):
        for group in ("first", "nonfinal", "last"):
            g = [
                r
                for r in rows
                if r["k"] == k
                and {
                    "first": r["step"] == 1,
                    "nonfinal": r["remaining"] > 0,
                    "last": r["remaining"] == 0,
                }[group]
            ]
            print(
                k,
                group,
                len(g),
                [sum(r[m] for r in g) for m in ("blank", "marker", "placeholder")],
            )


def panel(items):
    # Keep the target and instruction fixed as the number of gaps changes.
    selected = {1: [0], 2: [0, 7], 4: [0, 2, 5, 7], 8: list(range(8))}
    full = []
    rows = []
    names = [
        "node",
        "item",
        "data",
        "part",
        "size",
        "name",
        "flag",
        "seed",
        "line",
        "path",
        "kind",
        "zone",
        "root",
        "edge",
        "pair",
        "base",
    ]
    parents = sorted(
        i
        for i, x in items.items()
        if x.verify["kind"] == "code" and x.meta["view"] == "F-S" and x.meta["k"] == 8
    )
    assert len(parents) == 29
    for idx, i in enumerate(parents):
        x = items[i]
        layout = hole_layout(x.template, x.holes)
        possible = names[idx % len(names) :] + names[: idx % len(names)]
        value = next(
            v
            for v in possible
            if not re.search(r"\b" + v + r"\b", x.template + x.verify["tests"])
        )
        header = f"# Use the identifier {value} at every gap.\n"
        starts = [
            len(header)
            + start
            - sum(len(marker(previous)) - len(value) for _, _, previous in layout[:j])
            for j, (start, _, _) in enumerate(layout)
        ]
        expected = header + substitute(x.template, {h: value for _, _, h in layout})
        for k, sites in selected.items():
            hids = list(range(k))
            template = header
            holes = []
            last = 0
            for j, (start, end, h) in enumerate(layout):
                template += x.template[last:start]
                if j in sites:
                    q = sites.index(j)
                    template += marker(q)
                    holes.append(
                        {
                            "id": q,
                            "start": starts[j],
                            "end": starts[j] + len(value),
                            "gold_len": len(value),
                            "canvas_tokens": 3,
                            "role": x.holes[h]["role"],
                        }
                    )
                else:
                    template += value
                last = end
            template += x.template[last:]
            assert substitute(template, dict.fromkeys(hids, value)) == expected
            assert all(expected[h["start"] : h["end"]] == value for h in holes)
            constraints = [
                {"type": "exact", "holes": hids, "value": value},
                {"type": "python_identifier", "holes": hids},
            ]
            extent = holes[-1]["end"] - holes[0]["start"]
            meta = {
                "source": x.meta["source"],
                "parent": i,
                "k": k,
                "sites": sites,
                "extent": extent,
                "masked_tokens_total": 3 * k,
                "view": "F-S",
                "regime": "near" if extent <= 40 else ("mid" if extent <= 200 else "far"),
                "coord_type": "known_target",
            }
            y = Instance(
                "CC_known_target",
                f"known-{idx:02d}-k{k}",
                template,
                holes,
                constraints,
                x.verify,
                meta,
            )
            answer = dict.fromkeys(map(str, hids), value)
            assert verify(y, answer).ok
            assert not verify(y, {**answer, "0": "WrongName"}).ok
            full.append(y)
            rows.append(
                {
                    "id": y.id,
                    "parent": i,
                    "source": x.meta["source"],
                    "k": k,
                    "positions": " ".join(str(p + 1) for p in sites),
                    "target": value,
                    "extent": extent,
                    "positive": 1,
                    "wrong_accepted": 0,
                }
            )
    assert len(full) == 116
    write("nested_inputs.csv", rows)
    path = HERE / "tmp" / "known_target.jsonl"
    write_jsonl(path, full)
    print("Nested input checks", len(full), len(rows), "programs", len(parents))


if __name__ == "__main__":
    (HERE / "tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HERE / "tmp") as td:
        tempfile.tempdir = os.environ["TMPDIR"] = td
        items = instances("dev")
        diagnostic(items)
        panel(items)
