import json
from dataclasses import dataclass
from pathlib import Path

from filinglens.config import DATA_DIR

GOLDEN_SET_PATH = Path(__file__).resolve().parent / "golden" / "golden_set.jsonl"
CHUNKS_DIR = DATA_DIR / "chunks"
REFERENCE_CHUNKER = "section_aware"


@dataclass
class GoldSpan:
    ticker: str
    fiscal_year: str
    char_start: int
    char_end: int


def load_golden_set() -> list[dict]:
    with GOLDEN_SET_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


_chunk_span_index: dict[str, GoldSpan] | None = None


def _build_chunk_span_index() -> dict[str, GoldSpan]:
    index = {}
    for path in CHUNKS_DIR.glob(f"*_{REFERENCE_CHUNKER}.jsonl"):
        with path.open(encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                index[c["chunk_id"]] = GoldSpan(
                    ticker=c["ticker"],
                    fiscal_year=c["fiscal_year"],
                    char_start=c["char_start"],
                    char_end=c["char_end"],
                )
    return index


def get_chunk_span_index() -> dict[str, GoldSpan]:
    global _chunk_span_index
    if _chunk_span_index is None:
        _chunk_span_index = _build_chunk_span_index()
    return _chunk_span_index


def resolve_gold_spans(question: dict) -> list[GoldSpan]:
    """Map a golden question's gold_chunk_ids (always section-aware IDs, our ground
    truth chunker) to their (ticker, fiscal_year, char_start, char_end)."""
    index = get_chunk_span_index()
    return [index[cid] for cid in question["gold_chunk_ids"] if cid in index]


def is_relevant(retrieved: dict, gold_spans: list[GoldSpan]) -> bool:
    """A retrieved chunk (from ANY chunker) counts as relevant if it comes from the
    same filing as a gold chunk and its character range overlaps that gold chunk's
    range. This lets fixed/recursive/section-aware chunkers all be scored against
    ground truth defined in section-aware chunk IDs, even though their chunk
    boundaries differ.
    """
    for gold in gold_spans:
        if retrieved["ticker"] != gold.ticker or retrieved["fiscal_year"] != gold.fiscal_year:
            continue
        if retrieved["char_start"] < gold.char_end and retrieved["char_end"] > gold.char_start:
            return True
    return False
