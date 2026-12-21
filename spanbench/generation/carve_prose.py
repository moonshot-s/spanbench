"""Build repeated-name and rename tasks from prose.

DC-a masks mentions of one name. DC-b supplies the full document and a
replacement. The default linker groups exact strings using capitalization.
The optional spaCy linker falls back to that rule if it is unavailable.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from spanbench.generation.carve_code import DEFAULT_POLICY, MaskPolicy
from spanbench.generation.geometry import (
    DEFAULT_BINS,
    DistanceBins,
    SpanGeometry,
    measure,
    stratify,
)
from spanbench.generation.schema import Hole, Instance, marker
from spanbench.taskids import make_task_id
from spanbench.verifiers.locality import count_surface, tokenize

Span = tuple[int, int]

_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’.\-]*")
_SENT_END_RE = re.compile(r"[.!?]['\")\]]?\s")

# Common words at the start of a sentence can look like names.
_SENTENCE_STARTERS = frozenset(
    """
the a an this that these those he she it they we you i his her its their our your my
please note also however therefore thus meanwhile moreover furthermore additionally
if when while after before because since although though unless until as at by for
from in into of on to with without during per via and but or so yet not no all any
each every some most many few both several such other another same next last first
second third final total there here what which who whom whose when where why how
dear hi hello thanks thank regards sincerely best subject re fwd
""".split()
)

# The replacement must be absent from the original text.
_RENAME_POOL = (
    "Brightline",
    "Corvus",
    "Meridian",
    "Halcyon",
    "Ostara",
    "Vantage",
    "Quillon",
    "Thalos",
    "Nimbus",
    "Verity",
    "Kestrel",
    "Solace",
)


@dataclass(frozen=True)
class Mention:
    text: str
    start: int
    end: int
    sentence_initial: bool

    @property
    def span(self) -> Span:
        return (self.start, self.end)


@dataclass(frozen=True)
class EntityCluster:
    surface: str
    mentions: list[Mention]
    geometry: SpanGeometry
    linker: str  # "heuristic" | "spacy"

    @property
    def k(self) -> int:
        return len(self.mentions)

    @property
    def spans(self) -> list[Span]:
        return [m.span for m in self.mentions]


def _sentence_start_offsets(text: str) -> set[int]:
    """Return the character offsets of sentence starts."""
    starts = {0}
    for m in _SENT_END_RE.finditer(text):
        starts.add(m.end())
    for m in re.finditer(r"\n\s*", text):
        starts.add(m.end())
    return starts


def _unambiguously_entity(word: str) -> bool:
    """Recognize acronyms, mixed-case names and names containing digits."""
    if len(word) > 1 and word.isupper():  # NDA, ACME
        return True
    if re.match(r"^[A-Z][a-z]*\d", word):  # Q3, H2
        return True
    if re.match(r"^[A-Z][a-z]+[A-Z]", word):  # CamelCase
        return True
    return False


def _is_capitalized(word: str) -> bool:
    return bool(word) and word[0].isupper()


def find_mentions(
    document: str,
    *,
    min_k: int = 1,
    max_k: int | None = None,
    use_spacy: bool = False,
    bins: DistanceBins = DEFAULT_BINS,
    stoplist: frozenset[str] = _SENTENCE_STARTERS,
) -> list[EntityCluster]:
    """Group mentions by exact spelling and sort the groups by size.

    If requested, try spaCy first and record which linker actually ran.
    """
    linker = "heuristic"
    raw: list[Mention] = []

    if use_spacy:
        spacy_mentions = _spacy_mentions(document)
        if spacy_mentions is not None:
            raw, linker = spacy_mentions, "spacy"

    if linker == "heuristic":
        raw = _heuristic_mentions(document, stoplist)

    clusters: dict[str, list[Mention]] = {}
    for m in raw:
        clusters.setdefault(m.text, []).append(m)

    out: list[EntityCluster] = []
    for surface, mentions in clusters.items():
        k = len(mentions)
        if k < min_k or (max_k is not None and k > max_k):
            continue
        mentions = sorted(mentions, key=lambda m: m.start)
        out.append(
            EntityCluster(
                surface=surface,
                mentions=mentions,
                geometry=measure(document, [m.span for m in mentions], bins),
                linker=linker,
            )
        )
    # Deterministic: most mentions first, then longest surface, then alphabetical.
    out.sort(key=lambda c: (-c.k, -len(c.surface), c.surface))
    return out


def _heuristic_mentions(document: str, stoplist: frozenset[str]) -> list[Mention]:
    """Filter common sentence openers before merging adjacent capitalized words."""
    sent_starts = _sentence_start_offsets(document)
    words = [(m.group(0), m.start(), m.end()) for m in _WORD_RE.finditer(document)]

    # Find capitalized tokens.
    raw = [(w, s, e) for w, s, e in words if _is_capitalized(w) or _unambiguously_entity(w)]

    # Keep distinct forms such as acronyms even at the start of a sentence.
    kept = [
        (w, s, e) for w, s, e in raw if _unambiguously_entity(w) or w.lower() not in stoplist
    ]

    # Merge tokens separated by a single space.
    runs: list[tuple[str, int, int]] = []
    i = 0
    while i < len(kept):
        _w, start, end = kept[i]
        j = i + 1
        while j < len(kept) and document[end : kept[j][1]] == " ":
            end = kept[j][2]
            j += 1
        runs.append((document[start:end], start, end))
        i = j

    # A single title-case word at the start of a sentence needs additional evidence.
    surface_counts: dict[str, int] = {}
    mid_sentence: set[str] = set()
    for text, start, _end in runs:
        surface_counts[text] = surface_counts.get(text, 0) + 1
        if start not in sent_starts:
            mid_sentence.add(text)

    out: list[Mention] = []
    for text, start, end in runs:
        initial = start in sent_starts
        if " " in text or _unambiguously_entity(text.split()[0]):
            ok = True
        elif not initial or text in mid_sentence:
            ok = True
        else:
            ok = surface_counts[text] >= 2
        if ok:
            out.append(Mention(text, start, end, initial))
    return out


def _spacy_mentions(document: str) -> list[Mention] | None:
    """spaCy NER mentions, or None if spaCy/model unavailable."""
    try:  # pragma: no cover - exercised only when spaCy is installed
        import spacy
    except ImportError:
        return None
    try:  # pragma: no cover
        nlp = spacy.load("en_core_web_sm")
    except Exception:
        return None
    keep = {"PERSON", "ORG", "GPE", "LOC", "PRODUCT", "FAC", "NORP", "EVENT", "WORK_OF_ART"}
    sent_starts = _sentence_start_offsets(document)
    doc = nlp(document)
    return [
        Mention(e.text, e.start_char, e.end_char, e.start_char in sent_starts)
        for e in doc.ents
        if e.label_ in keep
    ]


def pick_rename(cluster: EntityCluster, document: str, seed: int) -> str:
    """Choose a replacement absent from the document using the supplied seed."""
    n = len(_RENAME_POOL)
    for offset in range(n):
        cand = _RENAME_POOL[(seed + offset) % n]
        if cand not in document and cand != cluster.surface:
            return cand
    raise ValueError("rename pool exhausted; add more surfaces to _RENAME_POOL")


_ENTITY_LIKE = r"^[A-Z][\w.'\-]*(?: [A-Z][\w.'\-]*)*$"


def carve_dc_a(
    document: str,
    cluster: EntityCluster,
    *,
    seed: int,
    source_tag: str,
    index: int = 0,
    task_id: str | None = None,
    family: str = "DC-a",
    tag: str | None = None,
    policy: MaskPolicy = DEFAULT_POLICY,
    bins: DistanceBins = DEFAULT_BINS,
) -> Instance:
    """Mask every mention; the model must fill them consistently."""
    # The reference name must satisfy the same constraints as a prediction.
    if not re.match(_ENTITY_LIKE, cluster.surface):
        raise ValueError(
            f"gold surface {cluster.surface!r} does not match the entity "
            f"constraint {_ENTITY_LIKE} that a DC-a instance imposes on its "
            f"fills, so no answer — including the gold one — could pass"
        )

    spans = cluster.spans
    k = len(spans)
    geom = measure(document, spans, bins)
    slots = policy.slots(k, cluster.surface)

    holes = [
        Hole(
            id=i,
            start=s,
            end=e,
            gold_len=e - s,
            canvas_tokens=slots[i],
            role="def" if i == 0 else "use",
        )
        for i, (s, e) in enumerate(spans)
    ]
    template = document
    for i in reversed(range(k)):
        h = holes[i]
        template = template[: h.start] + marker(i) + template[h.end :]

    hole_ids = [h.id for h in holes]
    if task_id is None:
        task_id = make_task_id(
            family,
            slug=source_tag,
            index=index,
            regime=geom.regime,
            tag=tag,
            k=k if family == "CC" else None,
        )

    return Instance(
        task="DC_a_entity_consistency",
        id=task_id,
        template=template,
        holes=[asdict(h) for h in holes],
        constraints=[
            {"type": "equal", "holes": hole_ids},
            {"type": "regex", "holes": hole_ids, "pattern": _ENTITY_LIKE},
        ],
        verify={"kind": "prose_consistency"},
        meta=_prose_meta(document, cluster, geom, slots, seed, source_tag, policy),
    )


def carve_dc_b(
    document: str,
    cluster: EntityCluster,
    *,
    seed: int,
    source_tag: str,
    index: int = 0,
    task_id: str | None = None,
    family: str = "DC-b",
    tag: str | None = None,
    rename_to: str | None = None,
    # The default limit of 1.0 records the unintended change rate without restricting it.
    ucr_max: float = 1.0,
    bins: DistanceBins = DEFAULT_BINS,
) -> Instance:
    """Build a full-document rename with marked character offsets and a change limit."""
    spans = cluster.spans

    # A valid rename must cover every occurrence counted by the verifier.
    # A surname can occur both alone and inside a longer name.
    n_in_document = count_surface(document, cluster.surface)
    if n_in_document != len(spans):
        raise ValueError(
            f"cluster {cluster.surface!r} licenses {len(spans)} span(s) but the "
            f"document has {n_in_document} word-boundary occurrence(s) of that "
            f"surface (likely nested inside a longer mention such as a full "
            f"name); a rename of the licensed spans alone would leave stale "
            f"mentions behind, so this cluster cannot form a DC-b instance"
        )

    geom = measure(document, spans, bins)
    new_name = rename_to or pick_rename(cluster, document, seed)

    if task_id is None:
        task_id = make_task_id(
            family,
            slug=source_tag,
            index=index,
            regime=geom.regime,
            tag=tag,
            k=len(spans) if family == "CC" else None,
        )

    instruction = (
        f"Rewrite the document below, replacing every mention of "
        f"{cluster.surface!r} with {new_name!r}. Change nothing else: keep all "
        f"other wording, punctuation, and formatting byte-for-byte identical. "
        f"Return only the full rewritten document."
    )

    meta = _prose_meta(document, cluster, geom, [], seed, source_tag, None)
    meta.update(
        {
            "instruction": instruction,
            "ucr_max": ucr_max,
            # The number of protected tokens is the denominator of the change rate.
            "n_outside_tokens": _count_outside(document, spans),
            "gold_rename_to": new_name,
        }
    )

    return Instance(
        task="DC_b_entity_edit",
        id=task_id,
        template=document,
        holes=[],
        constraints=[
            {"type": "replace_all", "spans": [list(s) for s in spans], "value": new_name},
            {"type": "ucr_at_most", "value": ucr_max},
        ],
        verify={
            "kind": "locality",
            "ucr_max": ucr_max,
            "rename_to": new_name,
            "original_surface": cluster.surface,
        },
        meta=meta,
        target_spans=[list(s) for s in spans],
    )


def _count_outside(document: str, spans: list[Span]) -> int:
    toks = tokenize(document)
    return sum(1 for t in toks if not any(t.start < e and t.end > s for s, e in spans))


def _prose_meta(document, cluster, geom, slots, seed, source_tag, policy) -> dict:
    meta = {
        "k": cluster.k,
        "seed": seed,
        "source": source_tag,
        "linker": cluster.linker,
        # All mentions share one replacement.
        "coord_type": "same_value",
        "view": policy.view if policy is not None else None,
        "masked_tokens_total": sum(slots),
        "canvas_tokens": list(slots),
        "span_lens": geom.span_lens,
        "distances": geom.as_meta(),
        "regime": geom.regime,
        "topology": "star",
        "kind": "entity",
        "doc_chars": len(document),
        "doc_tokens": len(tokenize(document)),
        # Instance.public() removes the reference answers.
        "gold_surface": cluster.surface,
    }
    if policy is not None:
        meta["mask_policy"] = asdict(policy)
    return meta


def build_instances(
    document: str,
    *,
    source_tag: str,
    seed: int = 0,
    variants: tuple[str, ...] = ("DC-a", "DC-b"),
    per_stratum: int = 1,
    min_k: int = 2,
    max_k: int | None = 8,
    use_spacy: bool = False,
    policy: MaskPolicy = DEFAULT_POLICY,
    bins: DistanceBins = DEFAULT_BINS,
    start_index: int = 0,
) -> list[Instance]:
    """Build infilling and rename tasks for the eligible mention groups."""
    clusters = find_mentions(document, min_k=min_k, max_k=max_k, use_spacy=use_spacy, bins=bins)
    buckets = stratify(clusters, key=lambda c: c.geometry.regime, per_stratum=per_stratum)

    out: list[Instance] = []
    idx = start_index
    for regime in ("near", "mid", "far"):
        for cluster in buckets.get(regime, []):
            if "DC-a" in variants:
                try:
                    out.append(
                        carve_dc_a(
                            document,
                            cluster,
                            seed=seed,
                            source_tag=source_tag,
                            index=idx,
                            policy=policy,
                            bins=bins,
                        )
                    )
                except ValueError:
                    # Uneven splits affect only the constant-total infilling tasks.
                    pass
            if "DC-b" in variants:
                try:
                    out.append(
                        carve_dc_b(
                            document,
                            cluster,
                            seed=seed,
                            source_tag=source_tag,
                            index=idx,
                            bins=bins,
                        )
                    )
                except ValueError:
                    # A longer name can contain an additional unmarked occurrence.
                    pass
            idx += 1
    return out


if __name__ == "__main__":
    doc = (
        "Subject: Q3 planning for Acme\n\n"
        "Dear Rivera,\n\n"
        "Acme has approved the Q3 budget. Please forward the Acme roadmap to "
        "Rivera before Friday so that the Q3 review can proceed. The NDA with "
        "Acme is already signed, and Rivera has a copy.\n\n"
        "Thanks,\nMorgan\n"
    )
    print("-- clusters --")
    for c in find_mentions(doc, min_k=1):
        print(
            f"  {c.surface:16s} k={c.k} extent={c.geometry.extent:3d} "
            f"regime={c.geometry.regime} linker={c.linker}"
        )

    print("\n-- DC-a --")
    cl = [c for c in find_mentions(doc, min_k=2) if c.surface == "Acme"][0]
    a = carve_dc_a(doc, cl, seed=0, source_tag="acme_memo")
    print(
        a.id,
        "| masked_total:",
        a.meta["masked_tokens_total"],
        "| canvas:",
        a.meta["canvas_tokens"],
    )
    print(a.template[:150].replace("\n", "\\n"))

    print("\n-- DC-b --")
    b = carve_dc_b(doc, cl, seed=0, source_tag="acme_memo")
    print(b.id, "| target_spans:", b.target_spans, "| n_outside:", b.meta["n_outside_tokens"])
    print(b.verify)
