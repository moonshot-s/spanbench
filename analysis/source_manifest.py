"""Identify the cached Wikipedia revision used for each article."""

from collections import defaultdict
import hashlib
import json
import re

from common import ROOT, digest, instances, write
from spanbench.generation.corpora import HUMANEVAL_URL, MBPP_URL, _slug, _truncate_to_sentence


def manifest():
    articles = []
    for split, folder, expected in [("dev", "data", 106), ("held", "heldout", 71)]:
        examples = defaultdict(list)
        for item in instances(split).values():
            if item.verify["kind"] in ("prose_consistency", "locality"):
                examples[item.meta["source"]].append(item)
        found = {}
        for path in sorted((ROOT / folder / "cache").glob("wiki*.json")):
            pages = json.loads(path.read_text())["query"]["pages"]
            for pid, rec in pages.items():
                tag = _slug(rec["title"], "wiki_" + pid)
                if tag not in examples:
                    continue
                assert tag not in found
                rev = rec["revisions"][0]["revid"]
                text = _truncate_to_sentence(rec["extract"].strip(), 1400)
                if split == "dev":
                    text += "\n"
                # A masked template must match its source everywhere outside the gaps.
                for item in examples[tag]:
                    parts = re.split(r"<HOLE_\d+>", item.template)
                    assert re.fullmatch(".+?".join(map(re.escape, parts)), text, re.S), item.id
                found[tag] = dict(
                    split=split,
                    source=tag,
                    page_id=pid,
                    revision_id=rev,
                    url=f"https://en.wikipedia.org/w/index.php?oldid={rev}",
                    sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                )
        assert len(found) == len(examples) == expected
        articles.extend(found[key] for key in sorted(found))
    write("wiki_revisions.csv", articles)
    write(
        "code_sources.csv",
        [
            dict(file=f, url=url, sha256=digest(ROOT / "data" / "cache" / f))
            for f, url in [("mbpp.jsonl", MBPP_URL), ("HumanEval.jsonl.gz", HUMANEVAL_URL)]
        ],
    )
    print("Matched every prose template to the archived extracts from 177 Wikipedia revisions.")


if __name__ == "__main__":
    manifest()
