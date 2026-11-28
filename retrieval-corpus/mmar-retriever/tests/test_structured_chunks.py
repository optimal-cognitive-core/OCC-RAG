"""Structure survives extraction and retrieval across document formats."""

import json
from collections.abc import Callable
from pathlib import Path

from mmar_retriever import search
from mmar_retriever.index import build_index
from mmar_retriever.text_documents import extract_text_document_chunks
from mmar_retriever.text_processing import Table, TextUnit, section_chunks, text_units


def test_ancestry_survives_subsections_and_stops_at_next_root() -> None:
    units = text_units(
        "# Machines\n\n## Cooling\n\n### Inspection\n\nCheck the fan.\n\n## Power\n\nCheck the cable.\n\n# Storage\n\nKeep dry."
    )
    chunks = section_chunks(units, "manual")
    assert (
        chunks[0]["text"] == "# Machines\n## Cooling\n### Inspection\n\nCheck the fan."
    )
    assert chunks[1]["text"] == "# Machines\n## Power\n\nCheck the cable."
    assert chunks[2]["text"] == "# Storage\n\nKeep dry."


def test_long_list_keeps_introduction_and_each_nested_group(tmp_path: Path) -> None:
    intro = "The Atlas machine supports these operating modes:"
    units = text_units(
        "# Operation\n\n"
        + intro
        + "\n\n"
        + "\n".join(
            f"▸ Mode {i}\n• Set the pressure to {i + 1} bars.\n• Inspect the valve before every operation."
            for i in range(6)
        )
    )
    chunks = section_chunks(units, "manual", chunk_size=240, overlap=30)
    assert len(chunks) > 1
    for chunk in chunks:
        assert intro in str(chunk["text"])
        assert "# Operation" in str(chunk["text"])
    for i in range(6):
        matches = [c for c in chunks if f"▸ Mode {i}" in str(c["text"])]
        assert len(matches) == 1
        assert f"{i + 1} bars" in str(matches[0]["text"])
        assert "Inspect the valve" in str(matches[0]["text"])
    path = tmp_path / "chunks.json"
    path.write_text(json.dumps(chunks))
    build_index(path, tmp_path / "index")
    assert all(
        "Atlas" in hit.text
        for hit in search(tmp_path / "index", "Atlas operating modes", limit=10)
    )


def test_tabs_inside_wrapped_bullets_do_not_create_tables() -> None:
    units = text_units(
        "•\t The first line continues\non the second line.\n• Another point."
    )
    assert len(units) == 2
    assert all(u.table is None and u.list_level == 0 for u in units)
    assert "continues on the second" in units[0].text


def test_table_headers_units_and_notes_survive_every_split() -> None:
    table = Table(
        ["Product", "Weight (kg)", "Capacity (L)"],
        [[f"Item{i}", str(i), str(i * 2)] for i in range(8)],
    )
    chunks = section_chunks(
        [
            TextUnit("# Specifications", heading=True),
            TextUnit("Table 1: Containers"),
            TextUnit("", table=table),
            TextUnit("Note: Values refer to empty containers."),
        ],
        "catalog",
        chunk_size=220,
    )
    assert len(chunks) > 1
    for c in chunks:
        assert "Table 1: Containers" in str(c["text"])
        assert "Weight (kg):" in str(c["text"]) and "Capacity (L):" in str(c["text"])
        assert "Note: Values refer to empty containers." in str(c["text"])
    text = "\n".join(str(c["text"]) for c in chunks)
    for i in range(8):
        assert f"Product: Item{i} | Weight (kg): {i} | Capacity (L): {i*2}" in text


def test_markdown_and_tsv_tables(tmp_path: Path) -> None:
    for text in [
        "Name\tMass (kg)\nBox\t42\nBag\t2",
        "| Name | Mass (kg) |\n| --- | ---: |\n| Box | 42 |\n| Bag | 2 |",
    ]:
        path = tmp_path / "table.txt"
        path.write_text(text)
        result = extract_text_document_chunks(path)
        assert "Name: Box | Mass (kg): 42" in str(result[0]["text"])
        assert "Name: Bag | Mass (kg): 2" in str(result[0]["text"])


def test_soft_hyphen_continuation_crosses_page_and_preserves_page_ids() -> None:
    chunks = section_chunks(
        [
            TextUnit("PROCEDURE", 1, True),
            TextUnit("Check the instru", 1, join_next=True),
            TextUnit("ments before use.", 2),
        ],
        "manual",
    )
    assert chunks[0]["text"] == "PROCEDURE\n\nCheck the instruments before use."
    assert chunks[0]["page_id"] == 1 and chunks[0]["page_ids"] == [1, 2]


def test_complete_paragraphs_overlap_only_at_sentence_boundaries() -> None:
    units = [
        TextUnit("First sentence has a specific purpose. Second sentence is short."),
        TextUnit(
            "Third sentence provides details. Fourth sentence finishes the point."
        ),
    ]
    chunks = section_chunks(units, "manual", chunk_size=110, overlap=35)
    assert str(chunks[1]["text"]).startswith(
        "Second sentence is short.\n\nThird sentence"
    )


def test_docx_lists_and_merged_table_headers(
    tmp_path: Path, make_docx: Callable[[Path, str], None]
) -> None:
    path = tmp_path / "manual.docx"
    make_docx(
        path,
        """
<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Equipment</w:t></w:r></w:p>
<w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr><w:r><w:t>Inspection</w:t></w:r></w:p>
<w:p><w:r><w:t>Inspect the following parts:</w:t></w:r></w:p>
<w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>Fan</w:t></w:r></w:p>
<w:p><w:pPr><w:numPr><w:ilvl w:val="1"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>Check rotation.</w:t></w:r></w:p>
<w:tbl>
<w:tr><w:trPr><w:tblHeader/></w:trPr><w:tc><w:p><w:r><w:t>Device</w:t></w:r></w:p></w:tc><w:tc><w:tcPr><w:gridSpan w:val="2"/></w:tcPr><w:p><w:r><w:t>Dimensions</w:t></w:r></w:p></w:tc></w:tr>
<w:tr><w:trPr><w:tblHeader/></w:trPr><w:tc><w:p><w:r><w:t>Name</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Width (mm)</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Height (mm)</w:t></w:r></w:p></w:tc></w:tr>
<w:tr><w:tc><w:p><w:r><w:t>Fan</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>100</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>200</w:t></w:r></w:p></w:tc></w:tr>
</w:tbl>""",
    )
    chunks = extract_text_document_chunks(path)
    assert all(str(c["text"]).startswith("Equipment\nInspection") for c in chunks)
    text = "\n".join(str(c["text"]) for c in chunks)
    assert "Inspect the following parts:" in text and "Check rotation." in text
    assert "Dimensions / Width (mm): 100" in text
    assert "Dimensions / Height (mm): 200" in text


def test_named_russian_sections_and_numbered_provisions_keep_ancestry() -> None:
    chunks = section_chunks(
        text_units(
            "Раздел III. Условия\n\nГлава 2. ПОРЯДОК\n\nСтатья 4. Подготовка\n\n1. Подготовьте документы.\n\n2. Подайте заявление.\n\nСтатья 5. Рассмотрение\n\nОжидайте ответа."
        ),
        "rules",
    )
    assert str(chunks[0]["text"]).startswith(
        "Раздел III. Условия\nГлава 2. ПОРЯДОК\nСтатья 4. Подготовка"
    )
    assert "2. Подайте заявление." in str(chunks[0]["text"])
    assert "Статья 4" not in str(chunks[1]["text"])
    assert "Глава 2" in str(chunks[1]["text"])


def test_isolated_heading_before_new_root_is_not_lost() -> None:
    chunks = section_chunks(
        text_units("## Notice\n\n# Manual\n\nRead carefully."), "manual"
    )
    assert chunks[0]["text"] == "## Notice"
    assert chunks[1]["text"] == "# Manual\n\nRead carefully."


def test_docx_single_header_row_table_keeps_contents(
    tmp_path: Path, make_docx: Callable[[Path, str], None]
) -> None:
    path = tmp_path / "single.docx"
    make_docx(
        path,
        "<w:tbl><w:tr><w:trPr><w:tblHeader/></w:trPr><w:tc><w:p><w:r><w:t>Label</w:t></w:r></w:p></w:tc></w:tr></w:tbl>",
    )
    assert "Label" in str(extract_text_document_chunks(path)[0]["text"])


def test_list_repeats_only_its_lead_in_not_preceding_background() -> None:
    background = (
        "Backgroundmarker "
        + "This paragraph describes the history of the equipment. " * 5
    )
    intro = "Inspect these components:"
    units = [
        TextUnit("# Maintenance", heading=True),
        TextUnit(background),
        TextUnit(intro),
    ]
    units += [
        TextUnit(
            f"• Part{i}: " + ("Check all connections carefully. " * 3), list_level=0
        )
        for i in range(5)
    ]
    chunks = section_chunks(units, "equipment", chunk_size=320, overlap=0)
    texts = [str(c["text"]) for c in chunks]
    assert sum(t.count("Backgroundmarker") for t in texts) == 1
    assert sum(t.count("This paragraph describes") for t in texts) == 5
    for text in texts:
        if intro in text:
            assert "• Part" in text
            assert "Backgroundmarker" not in text
    for i in range(5):
        assert any(f"Part{i}:" in t and intro in t for t in texts)


def test_wrapped_list_lead_in_is_attached_without_copying_the_previous_paragraph() -> (
    None
):
    units = [
        TextUnit("A complete background sentence."),
        TextUnit("The required materials"),
        TextUnit("are:"),
        TextUnit("• Paper.\n" + "Use uncoated sheets. " * 6, list_level=0),
        TextUnit("• Labels.\n" + "Use waterproof ink. " * 6, list_level=0),
    ]
    chunks = section_chunks(units, "instructions", chunk_size=200, overlap=0)
    texts = [str(c["text"]) for c in chunks]
    assert sum(t.count("A complete background sentence.") for t in texts) == 1
    assert all("•" in t for t in texts if "The required materials are:" in t)
    assert all(not t.endswith("are:") for t in texts)


def test_only_final_lead_in_sentence_is_repeated() -> None:
    background = "Backgroundmarker describes the experiment and its limitations."
    units = [TextUnit(background + " The measured quantities are:")]
    units += [
        TextUnit(f"• Quantity{i}: " + "Recorded every hour. " * 4, list_level=0)
        for i in range(5)
    ]
    chunks = section_chunks(units, "report", chunk_size=220, overlap=0)
    texts = [str(c["text"]) for c in chunks]
    assert sum(t.count(background) for t in texts) == 1
    assert all("• Quantity" in t for t in texts if "The measured quantities are:" in t)


def test_long_introduction_is_kept_once_with_first_item() -> None:
    intro = "Inspect the following components after disconnecting the main power supply and waiting until the rotating machinery has stopped:"
    units = [TextUnit(intro)] + [
        TextUnit(f"• Part{i}: check the connection.", list_level=0) for i in range(10)
    ]
    chunks = section_chunks(units, "safety", chunk_size=300, overlap=0)
    text = "\n".join(str(c["text"]) for c in chunks)
    assert text.count(intro) == 1
    assert any(intro in str(c["text"]) and "Part0:" in str(c["text"]) for c in chunks)
    assert all(len(str(c["text"])) <= 300 for c in chunks)


def test_oversized_intro_and_item_lose_no_words_or_detach_the_colon() -> None:
    intro = " ".join(f"contextword{i}" for i in range(80)) + ":"
    item = "• Instructions\n" + " ".join(f"actionword{i}" for i in range(80))
    chunks = section_chunks(
        [TextUnit(intro), TextUnit(item, list_level=0)],
        "large",
        chunk_size=200,
        overlap=0,
    )
    text = "\n".join(str(c["text"]) for c in chunks)
    for token in intro.split() + item.split():
        assert token in text.split()
    assert any(
        "contextword79:" in str(c["text"]) and "• Instructions" in str(c["text"])
        for c in chunks
    )
    assert all(len(str(c["text"])) <= 200 for c in chunks)


def test_repeated_intro_keeps_its_page_provenance() -> None:
    units = [TextUnit("Inspect these components:", 1)]
    units += [
        TextUnit(f"• Part{i}: " + "Check the connections. " * 4, 2, list_level=0)
        for i in range(5)
    ]
    chunks = section_chunks(units, "manual", chunk_size=200, overlap=0)
    assert len(chunks) > 1
    assert all(c.get("page_ids") == [1, 2] for c in chunks)
