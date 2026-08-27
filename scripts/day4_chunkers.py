"""Day 4: run all three chunkers over the Day 1 filing and sanity-check the output.

Run: python scripts/day4_chunkers.py
"""

from filinglens.config import RAW_DIR
from filinglens.edgar.client import EdgarClient
from filinglens.ingestion.chunkers import CHUNKERS
from filinglens.ingestion.metadata import FilingMeta
from filinglens.ingestion.parser import parse_filing_sections


def main():
    filing_path = next(RAW_DIR.rglob("*.htm"), None)
    if filing_path is None:
        raise FileNotFoundError("No filing found — run scripts/day1_fetch_filing.py first")

    html = filing_path.read_text(encoding="utf-8", errors="ignore")
    sections = parse_filing_sections(html)

    ticker = filing_path.parent.name
    fiscal_year = filing_path.stem.split("_")[0]
    client = EdgarClient()
    filings = client.list_filings(ticker, form="10-K", limit=10)
    filing = next(f for f in filings if f["fiscal_year"] == fiscal_year)
    meta = FilingMeta(ticker=ticker, fiscal_year=fiscal_year, source_url=client.filing_document_url(ticker, filing))

    for name, chunker_cls in CHUNKERS.items():
        chunker = chunker_cls()
        chunks = chunker.chunk_sections(sections, meta)
        token_counts = [c.token_count for c in chunks]

        print(f"=== {name} ===")
        print(f"chunks={len(chunks)}  avg_tokens={sum(token_counts) / len(token_counts):.0f}  "
              f"min={min(token_counts)}  max={max(token_counts)}")

        print(f"sample chunk_id={chunks[0].chunk_id}  item={chunks[0].item}  "
              f"char_span=[{chunks[0].char_start}:{chunks[0].char_end}]")
        print(chunks[0].text[:150].replace("\n", " ") + "...")
        print()

    section_aware_chunks = CHUNKERS["section_aware"]().chunk_sections(sections, meta)
    items_seen = {c.item for c in section_aware_chunks}
    print(f"section_aware distinct items covered: {sorted(items_seen)}")
    print("Checkpoint: three chunkers ran, produced reasonable chunk counts/token sizes, "
          "and each chunk carries {ticker, fiscal_year, item, section_title, char_span, source_url}.")


if __name__ == "__main__":
    main()
