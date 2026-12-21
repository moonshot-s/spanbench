"""Score subsets of the same eight saved answers."""

import itertools
import os
import tempfile

from common import HERE, instances, runs, write
from equal_budget import check, marker_layout, response


def nested():
    items = instances("dev")
    logs = runs("dev", items)
    rows = []
    groups = {}
    for i, x in items.items():
        if x.verify["kind"] != "code" or x.meta["k"] != 8:
            continue
        views = groups.setdefault((x.template, x.verify["tests"]), {})
        assert x.meta["view"] not in views
        views[x.meta["view"]] = i
    assert len(groups) == 29 and all(set(g) == {"F-S", "F-T"} for g in groups.values())
    for g in groups.values():
        for view, i in g.items():
            x = items[i]
            assert x.meta["source"] == items[g["F-S"]].meta["source"]
            assert x.constraints == items[g["F-S"]].constraints
            assert all(h["canvas_tokens"] == (3 if view == "F-S" else 1) for h in x.holes)
            order = [str(h) for _, _, h in marker_layout(x.template, x.holes)]
            assert len(order) == 8
            for key in ["ar_seq", "ar_repair", "dreamcoder"]:
                r = logs[key][i]
                ok = r["success"] if key == "ar_seq" else r["rounds"][0]["ok"]
                if ok:
                    # Every name must agree before the tests can run.
                    viable = True
                    agrees = [True] * 8
                else:
                    z, why = response(x, r, key, order)
                    if z is None:
                        assert why in ("parse_failure", "already_equal")
                        viable = False
                        agrees = [False] * 8
                    else:
                        # Invalid response keys fail at every subset size.
                        valid_keys = set(z) == set(order)
                        value = z.get(order[0], "")
                        viable = bool(
                            valid_keys and value and check(x, dict.fromkeys(order, value))
                        )
                        agrees = [z.get(h) == value for h in order]
                # Copy the first name into unchecked positions so the program tests stay the
                # same.
                start = int(viable)
                ends = int(start and agrees[-1])
                four = sum(
                    ends * int(agrees[j] and agrees[k])
                    for j, k in itertools.combinations(range(1, 7), 2)
                )
                all8 = int(viable and all(agrees))
                assert all8 == int(ok), (i, key)
                assert 15 * start >= 15 * ends >= four >= 15 * all8
                rows.append(
                    {
                        "id": i,
                        "pair": g["F-S"],
                        "source": x.meta["source"],
                        "view": view,
                        "region": x.meta["regime"],
                        "system": key,
                        "first": start,
                        "ends": ends,
                        "four_of_15": four,
                        "full": all8,
                    }
                )
    write("nested.csv", rows)
    for view in ["F-S", "F-T"]:
        for key in ["ar_seq", "ar_repair", "dreamcoder"]:
            subset = [r for r in rows if r["view"] == view and r["system"] == key]
            print(
                view,
                key,
                [sum(r[k] for r in subset) for k in ("first", "ends", "four_of_15", "full")],
            )


if __name__ == "__main__":
    (HERE / "tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HERE / "tmp") as td:
        tempfile.tempdir = os.environ["TMPDIR"] = td
        nested()
