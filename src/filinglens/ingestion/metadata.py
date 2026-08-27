from abc import ABC, abstractmethod
from dataclasses import dataclass

import tiktoken

from filinglens.ingestion.parser import ParsedSection

# Canonical order the 5 extracted sections appear in a real 10-K.
SECTION_ORDER = ["item1", "item1a", "item7", "item7a", "item8"]

ENCODING = tiktoken.get_encoding("cl100k_base")


@dataclass
class FilingMeta:
    ticker: str
    fiscal_year: str
    source_url: str


@dataclass
class Chunk:
    chunk_id: str
    text: str
    ticker: str
    fiscal_year: str
    item: str
    section_title: str
    char_start: int
    char_end: int
    source_url: str
    token_count: int
    chunker: str


class BaseChunker(ABC):
    name: str

    @abstractmethod
    def chunk_sections(self, sections: dict[str, ParsedSection], meta: FilingMeta) -> list[Chunk]: ...


def count_tokens(text: str) -> int:
    return len(ENCODING.encode(text))


def token_windows(text: str, chunk_tokens: int, overlap_pct: float) -> list[tuple[str, int, int]]:
    """Split text into overlapping token-sized windows.

    Returns (chunk_text, char_start, char_end) triples. We only use the tokenizer to
    decide *where* to cut — decode() is used purely to measure the character length of
    a token prefix, and the returned text is always sliced from the original string,
    so citations stay byte-for-byte aligned with the source rather than drifting
    through an encode/decode round trip.
    """
    if not text:
        return []
    token_ids = ENCODING.encode(text)
    stride = max(1, int(chunk_tokens * (1 - overlap_pct)))

    windows = []
    i = 0
    while i < len(token_ids):
        end = min(i + chunk_tokens, len(token_ids))
        char_start = len(ENCODING.decode(token_ids[:i])) if i > 0 else 0
        char_end = len(ENCODING.decode(token_ids[:end]))
        windows.append((text[char_start:char_end], char_start, char_end))
        if end == len(token_ids):
            break
        i += stride
    return windows


def concat_sections(sections: dict[str, ParsedSection]) -> tuple[str, list[tuple[int, int, str, ParsedSection]]]:
    """Concatenate the available sections in canonical order.

    Returns the combined text plus, for each section, its (doc_start, doc_end,
    section_key, ParsedSection) span within that combined text — used by chunkers
    that ignore section boundaries to map a chunk back to a section tag and an
    approximate filing-absolute char span.
    """
    parts = []
    spans = []
    offset = 0
    for key in SECTION_ORDER:
        section = sections.get(key)
        if section is None:
            continue
        parts.append(section.text)
        spans.append((offset, offset + len(section.text), key, section))
        offset += len(section.text) + 1  # +1 for the "\n" joiner below
    return "\n".join(parts), spans


def section_for_doc_offset(
    spans: list[tuple[int, int, str, ParsedSection]], doc_offset: int
) -> tuple[str, ParsedSection]:
    for doc_start, doc_end, key, section in spans:
        if doc_start <= doc_offset < doc_end:
            return key, section
    key, section = spans[-1][2], spans[-1][3]
    return key, section


def filing_char_offset(spans: list[tuple[int, int, str, ParsedSection]], doc_offset: int) -> int:
    """Map an offset in the concatenated doc back to an approximate offset in the
    original filing's flattened text, using whichever section's own char_start the
    offset falls in."""
    for doc_start, doc_end, _key, section in spans:
        if doc_start <= doc_offset <= doc_end:
            return section.char_start + (doc_offset - doc_start)
    doc_start, doc_end, _key, section = spans[-1]
    return section.char_start + (doc_end - doc_start)
