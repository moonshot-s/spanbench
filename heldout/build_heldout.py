"""Build the held-out split from sources absent from the development split.

Run scripts/build_dataset.py first. This script reconstructs the development
bundles and excludes their programs before forming new bundles. It also
removes overlapping Wikipedia titles. It writes full and public records
and a summary under heldout/data/. Run corpus tests in an isolated environment.
"""

from __future__ import annotations

import collections
import hashlib
import json
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import build_dataset as dev
from spanbench.generation import carve_prose
from spanbench.generation.carve_code import (
    COORD_SAME_VALUE,
    COORD_STRUCTURAL,
    VIEWS,
    build_instances as build_code_instances,
)
from spanbench.generation.corpora import (
    WIKI_API,
    WIKI_TITLES,
    ProseDoc,
    _fetch,
    _slug,
    _truncate_to_sentence,
    load_humaneval,
    load_mbpp,
)
from spanbench.generation.schema import write_jsonl

SEED = 20260826
OUTDIR = Path(__file__).resolve().parent / "data"
CACHE = Path(__file__).resolve().parent / "cache"

# Exclude development titles before fetching articles.
HELDOUT_TITLES: tuple[str, ...] = (
    # scientists and mathematicians
    "Lise Meitner",
    "Dorothy Hodgkin",
    "Rosalind Franklin",
    "Barbara McClintock",
    "Linus Pauling",
    "Ernest Rutherford",
    "Niels Bohr",
    "Enrico Fermi",
    "Paul Dirac",
    "Erwin Schrödinger",
    "Max Planck",
    "Marie Tharp",
    "Inge Lehmann",
    "Cecilia Payne-Gaposchkin",
    "Annie Jump Cannon",
    "Henrietta Swan Leavitt",
    "Vera Rubin",
    "Subrahmanyan Chandrasekhar",
    "Srinivasa Ramanujan",
    "Sofia Kovalevskaya",
    "Évariste Galois",
    "Niels Henrik Abel",
    "Leonhard Euler",
    "Carl Friedrich Gauss",
    "Sophie Germain",
    "Mary Anning",
    "Alfred Wegener",
    "Rachel Carson",
    "Jane Goodall",
    "Santiago Ramón y Cajal",
    "Ignaz Semmelweis",
    "Edward Jenner",
    "Alexander Fleming",
    "Katalin Karikó",
    "Françoise Barré-Sinoussi",
    "May-Britt Moser",
    "John O'Keefe (neuroscientist)",
    "Roger Penrose",
    "Andrea Ghez",
    "Donna Strickland",
    # missions, places, organisations, artifacts, events
    "Apollo 8",
    "Apollo 12",
    "Skylab",
    "Pioneer 10",
    "Pioneer 11",
    "Viking 1",
    "Galileo (spacecraft)",
    "Magellan (spacecraft)",
    "Kepler space telescope",
    "Spitzer Space Telescope",
    "Perseverance (rover)",
    "Curiosity (rover)",
    "Atacama Desert",
    "Okavango Delta",
    "Sundarbans",
    "Ngorongoro",
    "Salar de Uyuni",
    "Cappadocia",
    "Meteora",
    "Mont-Saint-Michel",
    "Alhambra",
    "Hagia Sophia",
    "Borobudur",
    "Bagan",
    "Persepolis",
    "Palmyra",
    "Lascaux",
    "Nazca Lines",
    "Stonehenge",
    "Göbekli Tepe",
    "Çatalhöyük",
    "Pompeii",
    "Knossos",
    "Mohenjo-daro",
    "Great Zimbabwe",
    "Lalibela",
    "Ephesus",
    "Delphi",
    "Luxor",
    "Abu Simbel",
    "Valley of the Kings",
    "Los Alamos National Laboratory",
    "Jet Propulsion Laboratory",
    "Institute for Advanced Study",
    "Very Large Array",
    "LIGO",
    "Halley's Comet",
    "Comet Shoemaker–Levy 9",
    "Mount Tambora",
    "Mount Pinatubo",
    "Younger Dryas",
    "Bayeux Tapestry",
    "Voynich manuscript",
    "Domesday Book",
    "Epic of Gilgamesh",
)


def fetch_heldout_articles(titles, *, max_chars=1400, min_chars=500):
    """Cache each batch separately from development batches with the same index."""
    CACHE.mkdir(parents=True, exist_ok=True)
    out = []
    for start in range(0, len(titles), 20):
        batch = titles[start : start + 20]
        params = {
            "action": "query",
            "prop": "extracts|revisions",
            "rvprop": "ids",
            "explaintext": "1",
            "exintro": "1",
            "format": "json",
            "redirects": "1",
            "titles": "|".join(batch),
        }
        url = f"{WIKI_API}?{urllib.parse.urlencode(params)}"
        dest = CACHE / f"wiki_heldout_{start:03d}.json"
        _fetch(url, dest)
        data = json.loads(dest.read_text(encoding="utf-8"))
        for page in data.get("query", {}).get("pages", {}).values():
            text = (page.get("extract") or "").strip()
            revs = page.get("revisions") or [{}]
            if len(text) < min_chars:
                continue
            text = _truncate_to_sentence(text, max_chars)
            pid = str(page.get("pageid", ""))
            title = page.get("title", "")
            out.append(
                ProseDoc(
                    tag=_slug(title, f"wiki_{pid}"),
                    text=text,
                    origin="wikipedia",
                    origin_id=pid,
                    revision=str(revs[0].get("revid", "")),
                    url="https://en.wikipedia.org/wiki/"
                    + urllib.parse.quote(title.replace(" ", "_")),
                    license="CC BY-SA 4.0",
                )
            )
    return out


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)

    with (ROOT / "data" / "instances.jsonl").open(encoding="utf-8") as source:
        dev_instances = [json.loads(line) for line in source]
    used_cc_tags = {r["meta"]["source"] for r in dev_instances if r["id"].startswith("CC")}
    used_prose_tags = {r["meta"]["source"] for r in dev_instances if r["id"].startswith("DC")}
    print(
        f"development sources: {len(used_cc_tags)} code bundle tags, "
        f"{len(used_prose_tags)} articles"
    )

    print("loading code corpora (gated; executes each program)...")
    mbpp = load_mbpp(gate=True)
    he = load_humaneval(gate=True)
    docs = mbpp + he
    print(f"  gated pool: mbpp={len(mbpp)} humaneval={len(he)}")

    print("reconstructing the DEVELOPMENT bundles to recover members...")
    dev_bundles, _ = dev.make_bundles(docs, verbose=False)
    dev_in_band, _ = dev.filter_context_band(dev_bundles, lo=dev.BAND[0], hi=dev.BAND[1])
    used_programs: set[tuple[str, str]] = set()
    matched_tags = 0
    for b in dev_in_band:
        if b.tag in used_cc_tags:
            matched_tags += 1
            used_programs.update((o, m) for o in b.origins for m in b.members)
    # If a member ID could refer to either corpus, exclude it from both.
    print(
        f"  matched {matched_tags}/{len(used_cc_tags)} used tags; "
        f"excluding {len(used_programs)} (origin, program) pairs"
    )
    unmatched = used_cc_tags - {b.tag for b in dev_in_band}
    if unmatched:
        print(
            f"  WARNING: {len(unmatched)} used tags not reconstructed "
            f"(e.g. {sorted(unmatched)[:3]}); their first-member slugs are "
            f"excluded by tag instead"
        )

    def is_used(d):
        return (
            any((o, d.origin_id) in used_programs for o in (d.origin, "mbpp", "humaneval"))
            or d.tag in used_cc_tags
            or d.tag in unmatched
        )

    pool = [d for d in docs if not is_used(d)]
    print(f"  held-out program pool: {len(pool)} of {len(docs)}")

    print("bundling the held-out pool...")
    bundles, bundle_stats = dev.make_bundles(pool, verbose=False)
    in_band, band_rep = dev.filter_context_band(bundles, lo=dev.BAND[0], hi=dev.BAND[1])
    print(f"  {len(bundles)} bundles, {len(in_band)} in band {dev.BAND}")

    print("carving CC instances...")
    cc = []
    for i, b in enumerate(in_band):
        try:
            cc.extend(
                build_code_instances(
                    b.source,
                    tests=b.tests,
                    entry="",
                    source_tag=b.tag,
                    seed=SEED,
                    per_stratum=2,
                    views=VIEWS,
                    coord_types=(COORD_SAME_VALUE, COORD_STRUCTURAL),
                    start_index=i * 1000,
                )
            )
        except (SyntaxError, ValueError):
            pass
    print(f"  {len(cc)} CC instances")

    titles = tuple(t for t in HELDOUT_TITLES if t not in set(WIKI_TITLES))
    dropped = set(HELDOUT_TITLES) & set(WIKI_TITLES)
    if dropped:
        print(f"  dropped {len(dropped)} overlapping titles: {sorted(dropped)}")
    print(f"fetching {len(titles)} held-out articles...")
    arts = fetch_heldout_articles(titles)
    arts = [a for a in arts if a.tag not in used_prose_tags]
    print(f"  {len(arts)} articles usable (post length gate + tag check)")

    print("carving DC instances...")
    dc = []
    for i, b in enumerate(arts):
        for vi, policy in enumerate(VIEWS):
            dc.extend(
                carve_prose.build_instances(
                    b.text,
                    source_tag=b.tag,
                    seed=SEED,
                    per_stratum=2,
                    policy=policy,
                    variants=("DC-a",),
                    start_index=i * 1000 + vi * 250,
                )
            )
        dc.extend(
            carve_prose.build_instances(
                b.text,
                source_tag=b.tag,
                seed=SEED,
                per_stratum=2,
                variants=("DC-b",),
                start_index=i * 1000 + 750,
            )
        )
    print(f"  {len(dc)} DC instances")

    everything, n_dupes = dev.dedupe(cc + dc)
    kept = dev.balance(everything, per_cell=dev.PER_CELL_CAP, seed=SEED)
    print(f"balanced: {len(kept)} instances ({n_dupes} content dupes removed)")

    # Reject shared sources and duplicate task IDs.
    dev_ids = {r["id"] for r in dev_instances}
    clash = [i.id for i in kept if i.id in dev_ids]
    assert not clash, f"id collision with development set: {clash[:3]}"
    ho_cc_tags = {i.meta["source"] for i in kept if i.id.startswith("CC")}
    ho_dc_tags = {i.meta["source"] for i in kept if i.id.startswith("DC")}
    assert not (ho_cc_tags & used_cc_tags), "code source overlap"
    assert not (ho_dc_tags & used_prose_tags), "prose source overlap"

    ids = collections.Counter(i.id for i in kept)
    assert not [x for x, n in ids.items() if n > 1], "duplicate ids"

    n = write_jsonl(OUTDIR / "instances.heldout.jsonl", kept)
    write_jsonl(OUTDIR / "instances.heldout.public.jsonl", [i.public() for i in kept])
    blob = (OUTDIR / "instances.heldout.jsonl").read_bytes()
    digest = hashlib.sha256(blob).hexdigest()[:16]
    print(f"wrote {n} -> {OUTDIR / 'instances.heldout.jsonl'}  sha256:{digest}")

    print("verifying gold + probe answers (build gates)...")
    oracle = dev.oracle_check(kept)
    print(f"  solvable: {oracle['n_solvable']}/{oracle['n']}")
    for iid, why in oracle["failures"][:10]:
        print(f"  UNSOLVABLE {iid}: {why}", file=sys.stderr)

    # Count cases by task, mask rule and gap count.
    grid = collections.Counter()
    for i in kept:
        m = i.meta
        fam = i.id.split("-")[0]
        grid[(fam, m.get("coord_type"), m.get("view"), m.get("k"))] += 1
    print("\nper-cell yield (family, coord, view, k -> n):")
    for cell in sorted(grid, key=str):
        print(f"  {cell}: {grid[cell]}")

    lines = [
        "# Held-out test set — datasheet",
        "",
        f"Built {n} instances, seed {SEED}, sha256[:16] {digest}.",
        f"Sources: {len(ho_cc_tags)} code bundles (disjoint from all "
        f"{len(used_programs)} development programs), "
        f"{len(ho_dc_tags)} articles (disjoint from WIKI_TITLES).",
        f"Gates: gold+probe solvable {oracle['n_solvable']}/{oracle['n']}.",
        "",
        "Per-cell yield:",
        "",
    ] + [f"* {cell}: {grid[cell]}" for cell in sorted(grid, key=str)]
    (OUTDIR / "DATASHEET.heldout.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {OUTDIR / 'DATASHEET.heldout.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
