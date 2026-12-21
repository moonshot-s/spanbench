"""Test how changes at span boundaries affect the unintended change rate."""

from spanbench.verifiers.locality import ucr, find_span

DOC = "The meeting is on Friday at 3pm. Please bring the Q3 report and the signed contract."


def span_of(needle: str, doc: str = DOC):
    return [find_span(doc, needle)]


def test_identical_docs_zero():
    assert ucr(DOC, DOC, span_of("Friday")).ucr == 0.0


def test_surgical_edit_zero():
    edited = DOC.replace("Friday", "Monday")
    assert ucr(DOC, edited, span_of("Friday")).ucr == 0.0


def test_edit_outside_span_counts():
    # Model was asked to change "Friday" but also changed "3pm" -> "4pm".
    edited = DOC.replace("Friday", "Monday").replace("3pm", "4pm")
    r = ucr(DOC, edited, span_of("Friday"))
    assert r.ucr > 0.0
    assert "3pm" in r.changed_outside_tokens


def test_span_replaced_with_longer_text_zero():
    # Variable-length replacement inside the span must not leak.
    edited = DOC.replace("Friday", "the first Monday of next month")
    assert ucr(DOC, edited, span_of("Friday")).ucr == 0.0


def test_boundary_insertion_forgiven():
    # Inserting right at the span edge (a necessary join) is not penalized.
    edited = DOC.replace("Friday", "Monday morning")
    r = ucr(DOC, edited, span_of("Friday"))
    assert r.ucr == 0.0


def test_global_rewrite_high():
    edited = "We rescheduled everything; see the new invite for details."
    r = ucr(DOC, edited, span_of("Friday"))
    assert r.ucr > 0.5


def test_deletion_outside_counts():
    edited = DOC.replace("Friday", "Monday").replace(" and the signed contract", "")
    r = ucr(DOC, edited, span_of("Friday"))
    assert r.ucr > 0.0


def test_multi_span():
    spans = [find_span(DOC, "Friday"), find_span(DOC, "Q3")]
    edited = DOC.replace("Friday", "Monday").replace("Q3", "Q4")
    assert ucr(DOC, edited, spans).ucr == 0.0


def test_whole_doc_is_span():
    assert ucr(DOC, "anything", [(0, len(DOC))]).ucr == 0.0


def test_find_span_ambiguous_raises():
    import pytest

    with pytest.raises(ValueError):
        find_span("the", DOC)  # occurs multiple times
