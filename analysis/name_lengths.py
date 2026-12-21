"""Count the tokens in the first name proposed for each eight-gap program.

Use the published Qwen tokenizer and saved responses. The script rebuilds
prompts to verify their length hints and does not load a model.
"""

import argparse
from collections import Counter
import keyword
from pathlib import Path

from common import PACKAGE, OUT, ROOT, digest, instances, runs, write
from spanbench.runners.ar_repair import (
    _first_json_object,
    _strip_fence,
    build_propose_prompt,
)
from spanbench.runners.ar_seq import build_seq_prompt
from spanbench.runners.dllm_native import marker_layout

TOKENIZER_SHA256 = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"


def measure(path):
    from tokenizers import Tokenizer

    if digest(path) != TOKENIZER_SHA256:
        raise ValueError(
            "Expected the published Qwen tokenizer.json listed in docs/tokenizers.txt"
        )
    tokenizer = Tokenizer.from_file(str(path))
    for manifest, base, names in [
        (
            "inputs.sha256",
            ROOT,
            ["runs/followup/fu_ar_seq.jsonl", "runs/final/v2_ar_repair.jsonl"],
        ),
        (
            "benchmark.sha256",
            PACKAGE,
            ["spanbench/runners/ar_repair.py", "spanbench/runners/ar_seq.py"],
        ),
    ]:
        hashes = {}
        for line in (OUT / manifest).read_text().splitlines():
            expected, name = line.split("  ", 1)
            hashes[name] = expected
        for name in names:
            if digest(base / name) != hashes[name]:
                raise ValueError(f"Checksum mismatch for {name}")
    items = instances("dev")
    models = runs("dev", items)
    rows = []
    for key, x in sorted(items.items()):
        if (x.verify["kind"], x.meta["view"], x.meta["k"]) != ("code", "F-S", 8):
            continue
        first = marker_layout(x.template, x.holes)[0][2]
        prompts = build_seq_prompt(x, x.template, first), build_propose_prompt(x)
        assert all(p.count("(3 tokens)") == 8 for p in prompts)
        reply = models["ar_seq"][key]["rounds"][0]
        assert reply["parse_ok"] and len(reply["raw"]) < 800
        parsed = _first_json_object(_strip_fence(reply["raw"]))
        name = str(parsed[str(first)]).strip()
        assert name.isidentifier() and not keyword.iskeyword(name)
        # Measure just the name. JSON syntax and whitespace can affect token boundaries.
        encoded = tokenizer.encode(name, add_special_tokens=False)
        assert tokenizer.decode(encoded.ids) == name
        rows.append(dict(id=key, hint=3, isolated_tokens=len(encoded.ids)))
    assert len(rows) == 29
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path, help="Qwen2.5-Coder-7B tokenizer.json")
    results = measure(parser.parse_args().tokenizer)
    write("first_name_lengths.csv", results)
    print("Isolated identifier token counts", Counter(r["isolated_tokens"] for r in results))
