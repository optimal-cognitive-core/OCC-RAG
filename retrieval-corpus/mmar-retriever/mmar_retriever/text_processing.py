"""Conservative text cleanup and section-aware, word-safe retrieval chunks."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, replace

ZERO_BBOX = {"x_left": 0.0, "y_bottom": 0.0, "x_right": 0.0, "y_top": 0.0}
_BULLET = re.compile(r"^[•▪◦‣▸►➢–—-]\s+")
_NAMED_HEADING = re.compile(
    r"^(part|chapter|section|article|часть|раздел|глава|статья)\s+(?:\d+(?:\.\d+)*|[IVXLCDM]+)[.:]?\s+\S",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"[.!?。！？][\)\]»”\"\']*\s+")


@dataclass
class TextUnit:
    text: str
    page_id: int = 0
    heading: bool = False
    level: int | None = None
    list_level: int | None = None
    table: Table | None = None
    join_next: bool = False
    page_ids: tuple[int, ...] = ()
    font_size: float | None = None


@dataclass
class Table:
    headers: list[str]
    rows: list[list[str]]
    notes: list[str] = field(default_factory=list)
    caption: str = ""


def heading_level(text: str) -> int:
    named = _NAMED_HEADING.match(text)
    if named:
        return {
            "part": 0,
            "chapter": 1,
            "section": 2,
            "article": 3,
            "часть": 0,
            "раздел": 1,
            "глава": 2,
            "статья": 3,
        }[named[1].lower()]
    markdown = re.match(r"^(#{1,6})\s", text)
    if markdown:
        return len(markdown[1])
    numbered = re.match(r"^(\d+(?:\.\d+)*)[.)]?\s", text)
    return numbered[1].count(".") + 1 if numbered else 1


def clean_text(text: str) -> str:
    """Keep meaningful Unicode/punctuation; remove extraction controls.

    Soft hyphens explicitly mark discretionary breaks. Ordinary hyphens remain:
    a dictionary-free extractor cannot safely distinguish compounds from wraps.
    Join only one line break, never a blank-line paragraph boundary.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(?<=\w)\xad[ \t]*\n[ \t]*(?=\w)", "", text)
    text = text.replace("\xad", "")
    text = re.sub(r"(?<=\w)-[ \t]*\n[ \t]*(?=\w)", "-", text)
    text = re.sub(r"(?m)^[ \t]*[\uf0b4\uf0b7\uf0a7\uf02d\uf0d8][ \t]*", "▸ ", text)
    characters: list[str] = []
    for char in text:
        category = unicodedata.category(char)
        if char in "\n\t":
            characters.append(char)
        elif char in "\u200b\ufeff\u2060":
            continue
        elif category in ("Cc", "Co", "Cs"):
            characters.append(" ")
        else:
            characters.append(char)
    text = "".join(characters).translate(
        {
            ord(key): value
            for key, value in {
                "ﬀ": "ff",
                "ﬁ": "fi",
                "ﬂ": "fl",
                "ﬃ": "ffi",
                "ﬄ": "ffl",
                "\u2028": "\n",
                "\u2029": "\n\n",
            }.items()
        }
    )
    # Preserve tabs (table cell separators), but normalize other horizontal spaces.
    text = re.sub(r"[^\S\n\t]+", " ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def is_heading(text: str) -> bool:
    """Recognize explicit text headings without document-specific vocabulary."""
    text = text.strip()
    if not text or len(text) > 180 or len(text.split()) > 24:
        return False
    if _NAMED_HEADING.match(text):
        return True
    if re.match(r"^#{1,6}\s+\S", text):
        return True
    letters = "".join(c for c in text if c.isalpha())
    if len(letters) >= 3 and letters.isupper():
        return True
    return bool(
        re.match(r"^(?:\d+(?:\.\d+)+[.)]?|\d+[.)])\s+[^\W\d_]", text)
        and len(text.split()) <= 12
        and not text.endswith((".", ";", ","))
    )


def text_units(text: str, page_id: int = 0, *, heading: bool = False) -> list[TextUnit]:
    """Retain paragraphs, explicit headings, list items and delimited tables."""
    text = clean_text(text)
    if not text:
        return []
    if heading:
        return [TextUnit(" ".join(text.split()), page_id, True)]
    units: list[TextUnit] = []
    current: list[str] = []
    table_lines: list[str] = []

    def flush() -> None:
        if current:
            units.append(
                TextUnit(
                    " ".join(current),
                    page_id,
                    list_level=(
                        0
                        if _BULLET.match(current[0])
                        or re.match(r"^\d+[.)]\s", current[0])
                        else None
                    ),
                )
            )
            current.clear()

    def flush_table() -> None:
        if not table_lines:
            return
        separator = "\t" if "\t" in table_lines[0] else "|"
        rows = [
            [cell.strip() for cell in line.strip("|").split(separator)]
            for line in table_lines
        ]
        markdown = len(rows) > 1 and all(
            re.fullmatch(r":?-{3,}:?", c.replace(" ", "")) for c in rows[1]
        )
        if markdown:
            rows.pop(1)
        if (
            len(rows) >= 2
            and len(rows[0]) >= 2
            and all(len(r) == len(rows[0]) for r in rows)
        ):
            units.append(TextUnit("", page_id, table=Table(rows[0], rows[1:])))
        else:
            units.extend(TextUnit(line, page_id) for line in table_lines)
        table_lines.clear()

    for line in text.split("\n"):
        if ("\t" in line and not _BULLET.match(line)) or (line.count("|") >= 2):
            flush()
            table_lines.append(line)
            continue
        flush_table()
        if not line:
            flush()
            continue
        if is_heading(line):
            flush()
            units.append(TextUnit(line, page_id, True, heading_level(line)))
        elif _BULLET.match(line) or re.match(r"^\d+[.)]\s", line):
            flush()
            current.append(line)
        else:
            current.append(line)
    flush()
    flush_table()
    return units


def _windows(text: str, size: int, overlap: int) -> list[str]:
    """Prefer paragraph/sentence boundaries, with complete whitespace tokens.

    An individual token longer than size remains intact (a deliberate soft limit).
    Overlap is at most the requested number of characters, rounded to full tokens.
    """
    windows: list[str] = []
    start = 0
    while start < len(text):
        limit = min(start + size, len(text))
        end = limit
        if limit < len(text):
            minimum = start + size // 2
            paragraphs = [m.start() for m in re.finditer(r"\n\n", text[start:limit])]
            sentences = [m.end() for m in _SENTENCE.finditer(text, start, limit)]
            candidates = [start + n for n in paragraphs if start + n >= minimum]
            if not candidates:
                candidates = [n for n in sentences if n >= minimum]
            if candidates:
                end = candidates[-1]
            elif not text[limit].isspace() and not text[limit - 1].isspace():
                end = limit
                while end > start and not text[end - 1].isspace():
                    end -= 1
                if end == start:
                    end = limit
                    while end < len(text) and not text[end].isspace():
                        end += 1
        piece = text[start:end].strip()
        if piece:
            windows.append(piece)
        if end >= len(text):
            break
        # Start the overlap at a token start, with guaranteed forward progress.
        following = max(start + 1, end - min(overlap, size // 3))
        while following < end and not text[following - 1].isspace():
            following += 1
        while following < len(text) and text[following].isspace():
            following += 1
        start = following
    return windows


def _overlap_tail(text: str, budget: int) -> str:
    """Overlap complete sentences only; do not begin midway through a thought."""
    if len(text) <= budget:
        return text
    for match in _SENTENCE.finditer(text):
        tail = text[match.end() :].strip()
        if tail and len(tail) <= budget:
            return tail
    return ""


def _with_context(unit: TextUnit, context: TextUnit, text: str) -> TextUnit:
    pages = tuple(
        sorted(
            set(
                (unit.page_ids or (unit.page_id,))
                + (context.page_ids or (context.page_id,))
            )
        )
    )
    return replace(unit, text=text, page_ids=pages)


def _take_list_intro(paragraphs: list[TextUnit]) -> TextUnit | None:
    """Detach only an explicit trailing lead-in, not all preceding prose.

    The colon is a structural signal. Retain complete earlier sentences as
    ordinary content; join short unfinished fragments produced by PDF layout.
    No paraphrasing or document-specific vocabulary is used.
    """
    if not paragraphs or not paragraphs[-1].text.rstrip().endswith(":"):
        return None
    intro = paragraphs.pop()
    while (
        paragraphs
        and len(paragraphs[-1].text) <= 180
        and not paragraphs[-1].text.rstrip().endswith((".", "!", "?", ";", ":"))
    ):
        previous = paragraphs.pop()
        intro = _with_context(intro, previous, previous.text + " " + intro.text)
    boundaries = list(_SENTENCE.finditer(intro.text))
    if boundaries:
        split = boundaries[-1].end()
        paragraphs.append(replace(intro, text=intro.text[:split].strip()))
        intro = replace(intro, text=intro.text[split:].strip())
    return intro


def _split_list_item(unit: TextUnit, capacity: int) -> list[TextUnit]:
    """Keep a label with its subordinate text when an item exceeds the budget."""
    if len(unit.text) <= capacity:
        return [unit]
    label, separator, rest = unit.text.partition("\n")
    if separator and len(label) < capacity // 2:
        return [
            replace(unit, text=label + "\n" + part)
            for part in _windows(rest, capacity - len(label) - 1, 0)
        ]
    return [replace(unit, text=part) for part in _windows(unit.text, capacity, 0)]


def section_chunks(
    units: list[TextUnit],
    document_id: str,
    *,
    chunk_size: int = 1200,
    overlap: int = 150,
) -> list[dict[str, object]]:
    """Pack structural blocks with ancestral headings and list/table context.

    Sizes are soft for indivisible rows and unusually long headings/words.
    page_id identifies the first source page; page_ids retains all source pages
    in the serialized chunks (the current indexer only stores page_id).
    """
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
    chunks: list[dict[str, object]] = []
    headings: list[tuple[int, str]] = []
    body: list[TextUnit] = []

    def emit(text: str, pages: list[int]) -> None:
        if not text.strip():
            return
        ids = sorted(set(pages)) or [0]
        record: dict[str, object] = {
            "text": text.strip(),
            "document_id": document_id,
            "page_id": ids[0],
            "chunk_id": len(chunks),
            "bbox": dict(ZERO_BBOX),
        }
        if len(ids) > 1:
            record["page_ids"] = ids
        chunks.append(record)

    def pack(atoms: list[TextUnit], prefix: str, *, atomic: bool = False) -> None:
        prefix = prefix.strip()
        lead = prefix + "\n\n" if prefix else ""
        available = max(100, chunk_size - len(lead))
        pending: list[str] = []
        pages: list[int] = []
        for atom in atoms:
            parts = [atom.text] if atomic else _windows(atom.text, available, 0)
            for part in parts:
                source_pages = list(atom.page_ids or (atom.page_id,))
                if pending and len("\n\n".join([*pending, part])) > available:
                    emit(lead + "\n\n".join(pending), pages)
                    tail = (
                        ""
                        if atomic
                        else _overlap_tail(pending[-1], min(overlap, available // 3))
                    )
                    if tail and len(tail) + len(part) + 2 <= available:
                        pending = [tail]
                        pages = pages[-1:]
                    else:
                        pending, pages = [], []
                pending.append(part)
                pages.extend(source_pages)
        if pending:
            emit(lead + "\n\n".join(pending), pages)

    def flush() -> None:
        if not body:
            return
        prefix = "\n".join(text for _, text in headings)
        joined = "\n\n".join(u.text for u in body)
        if (
            not any(u.table is not None for u in body)
            and len(prefix) + len(joined) + 2 <= chunk_size
        ):
            emit(
                "\n\n".join(s for s in (prefix, joined) if s),
                [p for u in body for p in (u.page_ids or (u.page_id,))],
            )
            body.clear()
            return
        ordinary: list[TextUnit] = []
        i = 0
        while i < len(body):
            unit = body[i]
            if unit.table is not None:
                pack(ordinary, prefix)
                ordinary = []
                table = unit.table
                table_prefix = "\n\n".join(
                    s for s in (prefix, table.caption, *table.notes) if s
                )
                rows = [
                    replace(
                        unit,
                        text=" | ".join(
                            f"{header}: {value}"
                            for header, value in zip(table.headers, row, strict=True)
                        ),
                        table=None,
                    )
                    for row in table.rows
                ]
                pack(rows, table_prefix, atomic=True)
                i += 1
                continue
            if unit.list_level is None and not _BULLET.match(unit.text):
                ordinary.append(unit)
                i += 1
                continue
            intro = _take_list_intro(ordinary)
            pack(ordinary, prefix)
            ordinary = []
            # Repeated context has its own small budget. A long lead-in is
            # retained once with the first item, never copied into every item.
            intro_budget = min(
                chunk_size // 4, max(0, chunk_size // 3 - len(prefix) - 4)
            )
            repeat_intro = intro is not None and len(intro.text) <= intro_budget
            list_prefix = "\n\n".join(
                s
                for s in (
                    prefix,
                    intro.text if intro is not None and repeat_intro else "",
                )
                if s
            )
            groups: list[TextUnit] = []
            first_marker = unit.text[:1]
            root_level = unit.list_level or 0
            while i < len(body):
                item = body[i]
                if item.table is not None or (
                    item.list_level is None and not _BULLET.match(item.text)
                ):
                    break
                nested = (item.list_level or 0) > root_level or (
                    item.text[:1] != first_marker and bool(_BULLET.match(item.text))
                )
                if nested and groups:
                    last = groups[-1]
                    groups[-1] = replace(
                        last,
                        text=last.text + "\n" + item.text,
                        page_ids=tuple(
                            sorted(
                                set(
                                    (last.page_ids or (last.page_id,))
                                    + (item.page_ids or (item.page_id,))
                                )
                            )
                        ),
                    )
                else:
                    groups.append(item)
                i += 1
            capacity = max(100, chunk_size - len(list_prefix) - 2)
            expanded: list[TextUnit] = []
            if intro is not None and not repeat_intro:
                # For a lead-in longer than a chunk, only its final segment
                # needs to stay attached to the first item. Keep all earlier text.
                if (
                    len(intro.text) + min(len(groups[0].text), capacity // 2) + 2
                    > capacity
                ):
                    parts = _windows(intro.text, max(50, capacity // 2), 0)
                    pack([replace(intro, text=part) for part in parts[:-1]], prefix)
                    intro = replace(intro, text=parts[-1])
                first, *remaining = groups
                first_parts = _split_list_item(
                    first, max(1, capacity - len(intro.text) - 2)
                )
                expanded.append(
                    _with_context(
                        first_parts[0], intro, intro.text + "\n\n" + first_parts[0].text
                    )
                )
                expanded.extend(first_parts[1:])
                groups = remaining
            for group in groups:
                if intro is not None and repeat_intro:
                    group = _with_context(group, intro, group.text)
                expanded.extend(_split_list_item(group, capacity))
            pack(expanded, list_prefix, atomic=True)
        pack(ordinary, prefix)
        body.clear()

    prepared: list[TextUnit] = []
    for unit in units:
        if unit.table is not None:
            table = replace(unit.table, notes=list(unit.table.notes))
            if (
                prepared
                and re.match(r"(?i)^(table|таблица)\b", prepared[-1].text)
                and len(prepared[-1].text) <= 180
            ):
                table.caption = prepared.pop().text
            prepared.append(replace(unit, table=table))
        elif (
            prepared
            and prepared[-1].table is not None
            and re.match(r"(?i)^(\*|notes?[:.]|примечани)", unit.text)
        ):
            prepared[-1].table.notes.append(unit.text)
        else:
            prepared.append(unit)
    previous_heading = False
    for original in prepared:
        unit = replace(original, text=clean_text(original.text))
        if not unit.text and unit.table is None:
            continue
        if unit.heading or (
            unit.table is None and unit.list_level is None and is_heading(unit.text)
        ):
            flush()
            level = unit.level if unit.level is not None else heading_level(unit.text)
            if previous_heading and headings and headings[-1][0] == level:
                headings[-1] = (level, headings[-1][1] + "\n" + unit.text)
            else:
                if previous_heading and headings and headings[-1][0] > level:
                    # Preserve an isolated heading before an unrelated outer section.
                    emit("\n".join(text for _, text in headings), [original.page_id])
                while headings and headings[-1][0] >= level:
                    headings.pop()
                headings.append((level, unit.text))
            previous_heading = True
        else:
            previous_heading = False
            preceding = next(
                (i for i in range(len(body) - 1, -1, -1) if body[i].table is None), None
            )
            if (
                preceding is not None
                and body[preceding].join_next
                and unit.text
                and unit.text[0].islower()
                and unit.table is None
            ):
                previous = body[preceding]
                body[preceding] = replace(
                    previous,
                    text=previous.text.rstrip("\xad") + unit.text,
                    join_next=unit.join_next,
                    page_ids=tuple(
                        sorted(
                            set(
                                (previous.page_ids or (previous.page_id,))
                                + (unit.page_ids or (unit.page_id,))
                            )
                        )
                    ),
                )
                continue
            body.append(unit)
    flush()
    if not chunks and headings:
        emit("\n".join(text for _, text in headings), [units[0].page_id])
    return chunks
