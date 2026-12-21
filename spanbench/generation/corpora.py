"""Fetch, cache and filter Python programs and English Wikipedia passages.

The loaders run the MBPP and HumanEval tests before keeping a program.
Run them in an isolated environment. Wikipedia records include revision IDs.
"""

from __future__ import annotations

import ast
import gzip
import json
import re
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

# Keep cached responses outside the Python package.
CACHE_DIR = Path("data/cache")

MBPP_URL = (
    "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl"
)
HUMANEVAL_URL = (
    "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
)
WIKI_API = "https://en.wikipedia.org/w/api.php"

# Identify the client in requests to the Wikipedia API.
_UA = "SpanBench-benchmark-build/0.1 (research; contact via repository)"

# Estimate document length without loading a model tokenizer.
_CHARS_PER_TOKEN = 3.5


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text) / _CHARS_PER_TOKEN))


def _fetch(url: str, dest: Path, *, force: bool = False) -> Path:
    """Download `url` to `dest` unless already cached."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as fh:
        fh.write(r.read())
    return dest


@dataclass
class CodeDoc:
    """A Python program and the tests it passed during collection."""

    tag: str  # slug, becomes the task-id slug
    source: str
    tests: str
    entry: str
    origin: str  # "mbpp" | "humaneval"
    origin_id: str
    source_tokens: int = 0
    license: str = ""

    def __post_init__(self):
        self.source_tokens = estimate_tokens(self.source)


@dataclass
class ProseDoc:
    """One short document with repeated entity mentions."""

    tag: str
    text: str
    origin: str
    origin_id: str
    revision: str = ""
    url: str = ""
    source_tokens: int = 0
    license: str = ""

    def __post_init__(self):
        self.source_tokens = estimate_tokens(self.text)


def runs_clean(source: str, tests: str, *, timeout: float = 10.0) -> tuple[bool, str]:
    """Run the program and tests in a temporary directory with a time limit.

    Return the pass flag and failure reason. The subprocess shares the
    permissions of the builder.
    """
    program = source + "\n\n" + tests + "\n"
    try:
        compile(program, "<corpus>", "exec")
    except SyntaxError as e:
        return False, f"syntax error: {e.msg} at line {e.lineno}"
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "candidate.py"
        path.write_text(program, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(path)],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=td,
            )
        except subprocess.TimeoutExpired:
            return False, f"did not finish within {timeout:g}s"
    if proc.returncode != 0:
        first = (proc.stderr.strip().splitlines() or ["(no stderr)"])[-1]
        return False, f"tests failed: {first[:160]}"
    return True, ""


def _slug(text: str, fallback: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    s = re.sub(r"_+", "_", s)
    return s or fallback


def _entry_from_tests(source: str, tests: str) -> str | None:
    """The function the tests actually call, and that `source` defines."""
    try:
        defined = {
            n.name
            for n in ast.walk(ast.parse(source))
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
    except SyntaxError:
        return None
    try:
        tree = ast.parse(tests)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in defined
        ):
            return node.func.id
    return None


def _as_docstring(text: str) -> str:
    """Include the MBPP problem statement as the module docstring."""
    clean = text.replace('"""', "'''").strip()
    return f'"""{clean}"""\n\n'


def load_mbpp(
    *, limit: int | None = None, force: bool = False, gate: bool = True, timeout: float = 10.0
) -> list[CodeDoc]:
    """MBPP solutions that compile, define their entry point, and pass."""
    path = _fetch(MBPP_URL, CACHE_DIR / "mbpp.jsonl", force=force)
    out: list[CodeDoc] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            # Normalize line endings and tabs before computing offsets.
            code = rec["code"].replace("\r\n", "\n").replace("\r", "\n").expandtabs(4)
            tests = (
                "\n".join([rec.get("test_setup_code", "")] + list(rec.get("test_list", [])))
                .replace("\r\n", "\n")
                .expandtabs(4)
                .strip()
            )
            if not tests:
                continue
            entry = _entry_from_tests(code, tests)
            if entry is None:
                continue
            source = _as_docstring(rec["text"]) + code
            if gate:
                ok, _why = runs_clean(source, tests, timeout=timeout)
                if not ok:
                    continue
            out.append(
                CodeDoc(
                    tag=_slug(entry, f"mbpp_{rec['task_id']}"),
                    source=source,
                    tests=tests,
                    entry=entry,
                    origin="mbpp",
                    origin_id=str(rec["task_id"]),
                    license="CC-BY-4.0",
                )
            )
            if limit is not None and len(out) >= limit:
                break
    return out


def load_humaneval(
    *, limit: int | None = None, force: bool = False, gate: bool = True, timeout: float = 10.0
) -> list[CodeDoc]:
    path = _fetch(HUMANEVAL_URL, CACHE_DIR / "HumanEval.jsonl.gz", force=force)
    out: list[CodeDoc] = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            source = (rec["prompt"] + rec["canonical_solution"]).expandtabs(4)
            entry = rec["entry_point"]
            tests = rec["test"].expandtabs(4) + f"\ncheck({entry})\n"
            if gate:
                ok, _why = runs_clean(source, tests, timeout=timeout)
                if not ok:
                    continue
            out.append(
                CodeDoc(
                    tag=_slug(entry, rec["task_id"].replace("/", "_").lower()),
                    source=source,
                    tests=tests,
                    entry=entry,
                    origin="humaneval",
                    origin_id=rec["task_id"],
                    license="MIT",
                )
            )
            if limit is not None and len(out) >= limit:
                break
    return out


# Biographies often repeat surnames.
WIKI_BIO_TITLES: tuple[str, ...] = (
    "Ada Lovelace",
    "Alan Turing",
    "Grace Hopper",
    "Katherine Johnson",
    "Marie Curie",
    "Rosalind Franklin",
    "Barbara McClintock",
    "Dorothy Hodgkin",
    "Emmy Noether",
    "Sofia Kovalevskaya",
    "Srinivasa Ramanujan",
    "Alan Shepard",
    "Chinua Achebe",
    "Toni Morrison",
    "Gabriel García Márquez",
    "Jorge Luis Borges",
    "Zora Neale Hurston",
    "James Baldwin",
    "Ursula K. Le Guin",
    "Italo Calvino",
    "Hedy Lamarr",
    "Nikola Tesla",
    "Michael Faraday",
    "Lise Meitner",
    "Chien-Shiung Wu",
    "Subrahmanyan Chandrasekhar",
    "Jagadish Chandra Bose",
    "Cecilia Payne-Gaposchkin",
    "Vera Rubin",
    "Jocelyn Bell Burnell",
    "Fazlur Rahman Khan",
    "Zaha Hadid",
    "Oscar Niemeyer",
    "Lina Bo Bardi",
    "Wangari Maathai",
    "Jane Goodall",
    "Rachel Carson",
    "Alexander von Humboldt",
    "Mary Anning",
    "Florence Nightingale",
    "Ignaz Semmelweis",
    "Paul Erdős",
    "Claude Shannon",
    "Norbert Wiener",
    "Edsger W. Dijkstra",
    "Barbara Liskov",
    "Frances Allen",
    "Margaret Hamilton",
    "Radia Perlman",
    "Shafi Goldwasser",
    "Tim Berners-Lee",
    "Donald Knuth",
    "John von Neumann",
    "Alonzo Church",
    "Kurt Gödel",
    "Georg Cantor",
    "Henri Poincaré",
    "David Hilbert",
    "Maryam Mirzakhani",
    "Terence Tao",
    "Yitang Zhang",
    "Andrew Wiles",
    "Tu Youyou",
    "Youyou Tu",
    "Har Gobind Khorana",
    "Venkatraman Ramakrishnan",
    "Frances Kelsey",
    "Virginia Apgar",
    "Helen Taussig",
    "Patricia Bath",
    "Charles Drew",
    "Percy Julian",
    "George Washington Carver",
    "Norman Borlaug",
    "Gertrude Elion",
    "Rita Levi-Montalcini",
    "Christiane Nüsslein-Volhard",
    "Elizabeth Blackburn",
    "Carol Greider",
    "Jennifer Doudna",
)

# Other articles also supply repeated names without nested surnames.
WIKI_TOPIC_TITLES: tuple[str, ...] = (
    "Apollo 11",
    "Apollo 13",
    "Voyager 1",
    "Voyager 2",
    "Cassini–Huygens",
    "Hubble Space Telescope",
    "James Webb Space Telescope",
    "Chandrayaan-3",
    "Sputnik 1",
    "Mariner 9",
    "New Horizons",
    "Rosetta (spacecraft)",
    "Kyoto",
    "Reykjavík",
    "Valparaíso",
    "Marrakesh",
    "Samarkand",
    "Zanzibar",
    "Patagonia",
    "Kamchatka Peninsula",
    "Serengeti",
    "Galápagos Islands",
    "Great Barrier Reef",
    "Lake Baikal",
    "Mount Kilimanjaro",
    "Angkor",
    "Timbuktu",
    "Petra",
    "Machu Picchu",
    "Chichen Itza",
    "Bauhaus",
    "Bletchley Park",
    "CERN",
    "Bell Labs",
    "Xerox PARC",
    "Fermilab",
    "Arecibo Observatory",
    "Woods Hole Oceanographic Institution",
    "Transantarctic Mountains",
    "Danakil Depression",
    "Silk Road",
    "Hanseatic League",
    "Antikythera mechanism",
    "Rosetta Stone",
    "Dead Sea Scrolls",
    "Terracotta Army",
    "Krakatoa",
    "Tunguska event",
    "Carrington Event",
    "Chicxulub crater",
)

WIKI_TITLES: tuple[str, ...] = WIKI_BIO_TITLES + WIKI_TOPIC_TITLES


def _truncate_to_sentence(text: str, max_chars: int) -> str:
    """Stop at the last sentence boundary within the character limit."""
    if len(text) <= max_chars:
        return text.strip()
    window = text[:max_chars]
    cut = max(window.rfind(". "), window.rfind(".\n"))
    return (window[: cut + 1] if cut > 0 else window).strip()


def load_wikipedia_bios(
    *,
    titles: tuple[str, ...] = WIKI_TITLES,
    limit: int | None = None,
    force: bool = False,
    max_chars: int = 1400,
    min_chars: int = 500,
) -> list[ProseDoc]:
    """Fetch article introductions in batches and retain the revision IDs."""
    out: list[ProseDoc] = []
    # The API takes up to 20 titles per query for extracts.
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
        dest = CACHE_DIR / f"wiki_bios_{start:03d}.json"
        _fetch(url, dest, force=force)
        pages = json.loads(dest.read_text(encoding="utf-8"))["query"]["pages"]
        for _pid, page in sorted(pages.items(), key=lambda kv: kv[1].get("title", "")):
            extract = (page.get("extract") or "").strip()
            if not extract:
                continue
            text = _truncate_to_sentence(extract, max_chars)
            if len(text) < min_chars:
                continue
            revs = page.get("revisions") or [{}]
            title = page["title"]
            out.append(
                ProseDoc(
                    tag=_slug(title, f"wiki_{_pid}"),
                    text=text + "\n",
                    origin="wikipedia",
                    origin_id=title,
                    revision=str(revs[0].get("revid", "")),
                    url="https://en.wikipedia.org/wiki/"
                    + urllib.parse.quote(title.replace(" ", "_")),
                    license="CC-BY-SA-4.0",
                )
            )
            if limit is not None and len(out) >= limit:
                return out
    return out


@dataclass
class BandReport:
    """Counts before and after the length filter."""

    lo: int
    hi: int
    n_in: int = 0
    n_below: int = 0
    n_above: int = 0
    kept_tokens: list[int] = field(default_factory=list)

    @property
    def n_seen(self) -> int:
        return self.n_in + self.n_below + self.n_above

    def as_dict(self) -> dict:
        toks = sorted(self.kept_tokens)
        return {
            "band": [self.lo, self.hi],
            "n_seen": self.n_seen,
            "n_in_band": self.n_in,
            "n_below_band": self.n_below,
            "n_above_band": self.n_above,
            "kept_tokens_min": toks[0] if toks else None,
            "kept_tokens_median": toks[len(toks) // 2] if toks else None,
            "kept_tokens_max": toks[-1] if toks else None,
        }


def filter_context_band(docs, *, lo: int = 200, hi: int = 350):
    """Keep documents in the inclusive estimated length range and return the counts."""
    kept, rep = [], BandReport(lo=lo, hi=hi)
    for d in docs:
        t = d.source_tokens
        if t < lo:
            rep.n_below += 1
        elif t > hi:
            rep.n_above += 1
        else:
            rep.n_in += 1
            rep.kept_tokens.append(t)
            kept.append(d)
    return kept, rep


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Fetch and gate the source corpora.")
    p.add_argument("--limit", type=int, default=40)
    p.add_argument("--no-gate", action="store_true")
    args = p.parse_args()

    for name, loader in (("mbpp", load_mbpp), ("humaneval", load_humaneval)):
        docs = loader(limit=args.limit, gate=not args.no_gate)
        toks = sorted(d.source_tokens for d in docs)
        print(
            f"{name:10s} n={len(docs):4d} tokens min/med/max = "
            f"{toks[0]}/{toks[len(toks) // 2]}/{toks[-1]}"
        )
        _kept, rep = filter_context_band(docs)
        print(f"           band {rep.as_dict()}")

    bios = load_wikipedia_bios(limit=6)
    for b in bios:
        print(f"wiki  {b.tag:24s} rev={b.revision} tokens={b.source_tokens}")
