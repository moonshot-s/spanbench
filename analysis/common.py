"""Read the archived inputs and group model runs by split and system."""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
# The code ZIP puts spanbench/ at its root. The replication bundle uses benchmark/.
PACKAGE = HERE if (HERE / "spanbench").is_dir() else HERE / "benchmark"
sys.path.insert(0, str(PACKAGE))
from spanbench.generation.schema import read_jsonl

# SPANBENCH_ROOT points to the original inputs and run logs.
ROOT = Path(os.environ.get("SPANBENCH_ROOT", HERE.parent / "artifact")).resolve()
DATA = {
    "dev": (
        "data/instances.public.jsonl",
        "3617deced7f3f47d3240bc7c3d6ac1bf41975bed3e9b900632a70ba796e743ee",
    ),
    "held": (
        "heldout/data/instances.heldout.public.jsonl",
        "e63cd6616e5d4e422876a205f2c4efb32e11335d788fdd01810f40c6431f50b7",
    ),
}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_inputs():
    """Check the archived data and the code used for analysis before writing results."""
    for manifest, base in ((OUT / "inputs.sha256", ROOT), (OUT / "benchmark.sha256", PACKAGE)):
        for line in manifest.read_text().splitlines():
            sha, name = line.split("  ", 1)
            path = base / name
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing {name}. Full analysis needs the original datasets and logs. Set SPANBENCH_ROOT to their directory."
                )
            if digest(path) != sha:
                raise ValueError(f"Checksum mismatch for {name}")


def instances(split):
    name, expected = DATA[split]
    path = ROOT / name
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {name}. Set SPANBENCH_ROOT to the archived inputs directory."
        )
    if digest(path) != expected:
        raise ValueError(f"Unexpected dataset hash for {path}")
    rows = read_jsonl(path)
    index = {r.id: r for r in rows}
    assert len(rows) == len(index)
    return index


def write(name, records):
    records = list(records)
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def runs(split, items):
    """Merge run shards. Check coverage and reject duplicate instance IDs."""
    index = {}
    for parent in ("runs/final", "runs/followup", "heldout/runs"):
        for p in sorted((ROOT / parent).glob("*.jsonl")):
            held = p.name.startswith("ho_") or p.name.endswith("_heldout.jsonl")
            if held != (split == "held") or "oracle" in p.name:
                continue
            key = p.stem.split(".", 1)[0].split("_", 1)[1].removesuffix("_heldout")
            target = index.setdefault(key, {})
            for line in p.read_text().splitlines():
                r = json.loads(line)
                i = r["instance_id"]
                assert i in items and i not in target and len(r["rounds"]) == r["n_rounds"]
                assert r["cell"]["k"] == items[i].meta["k"]
                target[i] = r
    for key, rows in index.items():
        edit = key.startswith(("ar_patch", "window_"))
        assert set(rows) == {i for i in items if not edit or items[i].target_spans}, key
    return index
