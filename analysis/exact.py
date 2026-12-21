"""Check a rename against the full document or replacements at the marked offsets."""

from collections.abc import Mapping
import re


def expected(instance):
    """Check that the targets cover every whole mention, then replace them by offset."""
    text = instance.template
    old, new = (instance.verify[k] for k in ("original_surface", "rename_to"))
    spans = sorted(map(tuple, instance.target_spans or []))
    actual = [m.span() for m in re.finditer(r"(?<!\w)" + re.escape(old) + r"(?!\w)", text)]
    if not old or not new or old == new or not spans or actual != spans:
        raise ValueError("Targets must enumerate every whole mention once")
    for start, end in reversed(spans):
        text = text[:start] + new + text[end:]
    return text


def exact_edit(instance, document):
    # Exact comparison includes whitespace and capitalization.
    return isinstance(document, str) and document == expected(instance)


def exact_patch(instance, fills):
    """Require a replacement for every target. The editor ignores extra keys."""
    if not isinstance(fills, Mapping):
        return False
    expected(instance)
    return all(
        fills.get(str(i)) == instance.verify["rename_to"]
        for i in range(len(instance.target_spans))
    )
