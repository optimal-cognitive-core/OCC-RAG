"""Regression checks for meaningful boundaries, Unicode, and complete content."""

import re

import pytest

from mmar_retriever.text_processing import (
    TextUnit,
    clean_text,
    is_heading,
    section_chunks,
    text_units,
)


def test_cleanup_preserves_scientific_symbols_and_compounds() -> None:
    raw = "\ufeff\x07Текст\u00a0≥ 75; 25(OH)D, 1.2–1.6 μg, B₁₂, ⊕.\n\uf0b4 Label\nﬁnal supple\xad\nmentation high-\nrisk 600–800\u200b."
    cleaned = clean_text(raw)
    assert "Текст ≥ 75; 25(OH)D, 1.2–1.6 μg, B₁₂, ⊕." in cleaned
    assert "▸ Label" in cleaned
    assert "final supplementation high-risk 600–800." in cleaned
    assert not any(c in cleaned for c in ("\x07", "\ufeff", "\uf0b4", "\xad", "\u200b"))
    assert clean_text("word-\n\nNew paragraph") == "word-\n\nNew paragraph"
    assert (
        clean_text("表\t42\n\nالعربية русский 中文") == "表\t42\n\nالعربية русский 中文"
    )


@pytest.mark.parametrize("overlap", [0, 20, 99])
def test_boundaries_and_overlap_never_cut_or_lose_words(overlap: int) -> None:
    words = [f"слово{n}longword" for n in range(100)]
    chunks = section_chunks(
        [TextUnit(" ".join(words))], "test", chunk_size=100, overlap=overlap
    )
    covered: set[int] = set()
    for chunk in chunks:
        tokens = str(chunk["text"]).split()
        start = words.index(tokens[0])
        assert tokens == words[start : start + len(tokens)]
        assert len(str(chunk["text"])) <= 100
        covered.update(range(start, start + len(tokens)))
    assert covered == set(range(len(words)))


def test_long_url_is_kept_intact() -> None:
    url = "https://example.org/" + "a" * 300
    chunks = section_chunks(
        [TextUnit("Before " + url + " after")], "test", chunk_size=100, overlap=20
    )
    assert any(url in str(c["text"]) for c in chunks)
    assert "Before" in str(chunks[0]["text"])
    assert "after" in str(chunks[-1]["text"])


def test_sections_repeat_heading_and_do_not_mix_topics() -> None:
    words = [f"alpha{n}" for n in range(70)]
    text = (
        "# First topic\n\n" + " ".join(words) + "\n\n2. Second topic\n\nBeta paragraph."
    )
    chunks = section_chunks(text_units(text), "test", chunk_size=120, overlap=20)
    assert len(chunks) > 2
    assert all(str(c["text"]).startswith("# First topic\n\n") for c in chunks[:-1])
    assert all("Beta" not in str(c["text"]) for c in chunks[:-1])
    assert str(chunks[-1]["text"]) == "2. Second topic\n\nBeta paragraph."
    found = set(re.findall(r"alpha\d+", " ".join(str(c["text"]) for c in chunks)))
    assert found == set(words)


def test_numeric_body_and_simple_lists_are_not_headings() -> None:
    assert not is_heading("600 to 5000 units, with an estimated")
    text = "FACTORS\nThe factors are:\n\n• Where you live\n• How you live\n• Your conditions\n\nOrdinary explanation."
    chunks = section_chunks(text_units(text), "test")
    assert len(chunks) == 1
    assert str(chunks[0]["text"]).startswith("FACTORS\n\n")


def test_short_nested_list_stays_together() -> None:
    units = text_units(
        "\uf0b4 First group\n• First explanation.\n\uf0b4 Second group\n• Second explanation."
    )
    chunks = section_chunks(units, "test")
    assert len(chunks) == 1
    assert "First group" in str(chunks[0]["text"])
    assert "Second group" in str(chunks[0]["text"])


def test_sentence_boundary_preferred_to_arbitrary_word() -> None:
    text = (
        "The first sentence has enough words to approach the desired boundary. "
        + "Second sentence " * 10
    )
    chunks = section_chunks([TextUnit(text)], "test", chunk_size=100, overlap=0)
    assert str(chunks[0]["text"]).endswith("boundary.")
