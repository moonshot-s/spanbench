"""Represent infilling and rename tasks and read or write them as JSON lines."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

# Marker template. `<HOLE_0>`, `<HOLE_1>`, ...
HOLE_MARKER = "<HOLE_{i}>"


@dataclass(frozen=True)
class Hole:
    id: int
    start: int  # Start offset in the original text, inclusive.
    end: int  # End offset, exclusive.
    gold_len: int  # Number of characters in the original span.
    canvas_tokens: int  # Mask tokens allocated to this gap.
    role: str = "use"  # Binding or use.


@dataclass
class Instance:
    task: str
    id: str
    template: str
    holes: list[dict]
    constraints: list[dict]
    verify: dict
    meta: dict
    # Character ranges to replace in a full-document rename.
    target_spans: list[list[int]] | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> "Instance":
        d = json.loads(line)
        return cls(**d)

    def public(self) -> "Instance":
        """Return a copy without the reference answer fields."""
        meta = {k: v for k, v in self.meta.items() if not k.startswith("gold")}
        return Instance(
            self.task,
            self.id,
            self.template,
            self.holes,
            self.constraints,
            self.verify,
            meta,
            self.target_spans,
        )


def marker(i: int) -> str:
    return HOLE_MARKER.format(i=i)


def substitute(template: str, fills: dict[int, str]) -> str:
    """Replace available markers and leave missing ones visible to the verifier."""
    out = template
    for i, fill in fills.items():
        out = out.replace(marker(i), fill)
    return out


def render_canvas(template: str, holes: list[dict], mask_token: str) -> str:
    """Expand each marker to the allocated number of mask tokens."""
    out = template
    for h in holes:
        out = out.replace(marker(h["id"]), mask_token * int(h["canvas_tokens"]))
    return out


def write_jsonl(path, instances) -> int:
    import pathlib

    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for inst in instances:
            fh.write(inst.to_json() + "\n")
            n += 1
    return n


def read_jsonl(path) -> list[Instance]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(Instance.from_json(line))
    return out
