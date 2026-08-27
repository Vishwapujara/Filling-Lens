from langchain_text_splitters import RecursiveCharacterTextSplitter

from filinglens.ingestion.metadata import (
    SECTION_ORDER,
    BaseChunker,
    Chunk,
    FilingMeta,
    concat_sections,
    count_tokens,
    filing_char_offset,
    section_for_doc_offset,
    token_windows,
)
from filinglens.ingestion.parser import ParsedSection


class FixedChunker(BaseChunker):
    """Every chunk is exactly `chunk_tokens` tokens with `overlap_pct` overlap,
    cutting straight through the concatenated sections with no regard for where one
    Item ends and the next begins. This is the naive baseline the bake-off (Phase 2)
    compares against section-aware chunking — a chunk landing across e.g. Item 1A and
    Item 7 gets tagged with whichever section contains its start, which is an
    intentional flaw this chunker has and section-aware doesn't.
    """

    name = "fixed"

    def __init__(self, chunk_tokens: int = 512, overlap_pct: float = 0.10):
        self.chunk_tokens = chunk_tokens
        self.overlap_pct = overlap_pct

    def chunk_sections(self, sections: dict[str, ParsedSection], meta: FilingMeta) -> list[Chunk]:
        combined_text, spans = concat_sections(sections)
        if not spans:
            return []

        chunks = []
        windows = token_windows(combined_text, self.chunk_tokens, self.overlap_pct)
        for i, (text, doc_start, doc_end) in enumerate(windows):
            _section_key, section = section_for_doc_offset(spans, doc_start)
            chunks.append(
                Chunk(
                    chunk_id=f"{meta.ticker}_{meta.fiscal_year}_fixed_{i:03d}",
                    text=text,
                    ticker=meta.ticker,
                    fiscal_year=meta.fiscal_year,
                    item=section.item,
                    section_title=section.section_title,
                    char_start=filing_char_offset(spans, doc_start),
                    char_end=filing_char_offset(spans, doc_end),
                    source_url=meta.source_url,
                    token_count=count_tokens(text),
                    chunker=self.name,
                )
            )
        return chunks


class RecursiveChunker(BaseChunker):
    """LangChain's RecursiveCharacterTextSplitter: still ignores Item boundaries like
    FixedChunker, but respects paragraph/sentence boundaries when choosing where to
    cut, rather than slicing at an arbitrary token offset mid-sentence.
    """

    name = "recursive"

    def __init__(self, chunk_tokens: int = 512, overlap_pct: float = 0.10):
        self.chunk_tokens = chunk_tokens
        self.overlap_pct = overlap_pct
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_tokens,
            chunk_overlap=int(chunk_tokens * overlap_pct),
            length_function=count_tokens,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def chunk_sections(self, sections: dict[str, ParsedSection], meta: FilingMeta) -> list[Chunk]:
        combined_text, spans = concat_sections(sections)
        if not spans:
            return []

        # LangChain's own `add_start_index` tracking is not reliable on our documents:
        # when a phrase repeats elsewhere in a 100k+ character filing, its internal
        # search can silently return the wrong occurrence, pointing a chunk's
        # char_span at a completely different section than its actual text. Recompute
        # offsets ourselves with a forward-only search instead of trusting it.
        texts = self._splitter.split_text(combined_text)
        chunks = []
        search_from = 0
        for i, text in enumerate(texts):
            doc_start = combined_text.find(text, max(0, search_from - 50))
            if doc_start == -1:
                doc_start = combined_text.find(text)
            if doc_start == -1:
                continue  # chunk text not found verbatim (shouldn't happen); skip rather than mis-tag it
            doc_end = doc_start + len(text)
            search_from = doc_start + 1

            _section_key, section = section_for_doc_offset(spans, doc_start)
            chunks.append(
                Chunk(
                    chunk_id=f"{meta.ticker}_{meta.fiscal_year}_recursive_{i:03d}",
                    text=text,
                    ticker=meta.ticker,
                    fiscal_year=meta.fiscal_year,
                    item=section.item,
                    section_title=section.section_title,
                    char_start=filing_char_offset(spans, doc_start),
                    char_end=filing_char_offset(spans, doc_end),
                    source_url=meta.source_url,
                    token_count=count_tokens(text),
                    chunker=self.name,
                )
            )
        return chunks


class SectionAwareChunker(BaseChunker):
    """Chunks stay within one section — Item 1A never bleeds into Item 7 — with a
    higher overlap (15%) at section boundaries, since (unlike Fixed/Recursive) there's
    no neighboring section content a chunk can lean on for context at the edges.
    """

    name = "section_aware"

    def __init__(self, chunk_tokens: int = 512, overlap_pct: float = 0.15):
        self.chunk_tokens = chunk_tokens
        self.overlap_pct = overlap_pct

    def chunk_sections(self, sections: dict[str, ParsedSection], meta: FilingMeta) -> list[Chunk]:
        chunks = []
        chunk_idx = 0
        for key in SECTION_ORDER:
            section = sections.get(key)
            if section is None:
                continue
            for text, local_start, local_end in token_windows(section.text, self.chunk_tokens, self.overlap_pct):
                chunks.append(
                    Chunk(
                        chunk_id=f"{meta.ticker}_{meta.fiscal_year}_section_aware_{chunk_idx:03d}",
                        text=text,
                        ticker=meta.ticker,
                        fiscal_year=meta.fiscal_year,
                        item=section.item,
                        section_title=section.section_title,
                        char_start=section.char_start + local_start,
                        char_end=section.char_start + local_end,
                        source_url=meta.source_url,
                        token_count=count_tokens(text),
                        chunker=self.name,
                    )
                )
                chunk_idx += 1
        return chunks


CHUNKERS: dict[str, type[BaseChunker]] = {
    "fixed": FixedChunker,
    "recursive": RecursiveChunker,
    "section_aware": SectionAwareChunker,
}


def get_chunker(name: str) -> BaseChunker:
    return CHUNKERS[name]()
