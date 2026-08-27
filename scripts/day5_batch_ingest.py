"""Day 5: batch-ingest 10 tickers x 3 fiscal years = 30 filings.

Fetches (if not already on disk), parses into 5 sections, chunks with all three
strategies, and writes one JSONL file per (ticker, fiscal_year, chunker) under
data/chunks/. Re-running is a no-op for anything already ingested.

Run: python scripts/day5_batch_ingest.py
"""

import dataclasses
import json
import logging

from filinglens.config import DATA_DIR
from filinglens.edgar.client import EdgarClient
from filinglens.ingestion.chunkers import CHUNKERS
from filinglens.ingestion.metadata import FilingMeta
from filinglens.ingestion.parser import parse_filing_sections

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

TICKERS = ["NVDA", "AMD", "AAPL", "MSFT", "TSLA", "JPM", "PFE", "XOM", "WMT", "NFLX"]
FISCAL_YEARS_PER_TICKER = 3
CHUNKS_DIR = DATA_DIR / "chunks"
EXPECTED_SECTIONS = ["item1", "item1a", "item7", "item7a", "item8"]


def output_path(chunker_name: str, ticker: str, fiscal_year: str):
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    return CHUNKS_DIR / f"{ticker}_{fiscal_year}_{chunker_name}.jsonl"


def main():
    client = EdgarClient()
    chunkers = {name: cls() for name, cls in CHUNKERS.items()}

    total_filings = 0
    skipped_filings = 0
    total_chunks = {name: 0 for name in chunkers}
    missing_sections_log = []
    reference_pointer_log = []

    for ticker in TICKERS:
        try:
            filings = client.list_filings(ticker, form="10-K", limit=FISCAL_YEARS_PER_TICKER)
        except Exception:
            logger.exception("Failed to list filings for %s, skipping ticker", ticker)
            continue

        for filing in filings:
            fiscal_year = filing["fiscal_year"]
            out_paths = {name: output_path(name, ticker, fiscal_year) for name in chunkers}

            if all(p.exists() for p in out_paths.values()):
                logger.info("[%s %s] already ingested, skipping", ticker, fiscal_year)
                skipped_filings += 1
                continue

            logger.info("[%s %s] downloading + parsing...", ticker, fiscal_year)
            try:
                filing_path = client.download_filing(ticker, filing)
                html = filing_path.read_text(encoding="utf-8", errors="ignore")
                sections = parse_filing_sections(html)
            except Exception:
                logger.exception("[%s %s] failed to fetch/parse, skipping", ticker, fiscal_year)
                continue

            missing = [key for key in EXPECTED_SECTIONS if key not in sections]
            if missing:
                logger.warning("[%s %s] missing sections: %s", ticker, fiscal_year, missing)
                missing_sections_log.append((ticker, fiscal_year, missing))

            ref_pointers = [key for key, section in sections.items() if section.is_reference_pointer]
            if ref_pointers:
                logger.warning(
                    "[%s %s] reference-pointer sections (real content lives elsewhere in the doc): %s",
                    ticker, fiscal_year, ref_pointers,
                )
                reference_pointer_log.append((ticker, fiscal_year, ref_pointers))

            meta = FilingMeta(
                ticker=ticker,
                fiscal_year=fiscal_year,
                source_url=client.filing_document_url(ticker, filing),
            )

            for name, chunker in chunkers.items():
                out_path = out_paths[name]
                if out_path.exists():
                    continue
                chunks = chunker.chunk_sections(sections, meta)
                with out_path.open("w", encoding="utf-8") as f:
                    for chunk in chunks:
                        f.write(json.dumps(dataclasses.asdict(chunk)) + "\n")
                total_chunks[name] += len(chunks)
                logger.info("[%s %s] %s -> %d chunks", ticker, fiscal_year, name, len(chunks))

            total_filings += 1

    print()
    print(f"Ingested {total_filings} filings this run ({skipped_filings} already up to date)")
    for name, count in total_chunks.items():
        print(f"  {name}: {count} new chunks written")

    if missing_sections_log:
        print(f"\n{len(missing_sections_log)} filing(s) had missing sections:")
        for ticker, fy, missing in missing_sections_log:
            print(f"  {ticker} {fy}: {missing}")

    if reference_pointer_log:
        print(f"\n{len(reference_pointer_log)} filing(s) have reference-pointer sections "
              f"(content incorporated by reference elsewhere in the document):")
        for ticker, fy, pointers in reference_pointer_log:
            print(f"  {ticker} {fy}: {pointers}")

    print()
    print("Checkpoint: re-run this script — it should report 0 new chunks written and "
          "log every filing as already ingested (idempotent).")


if __name__ == "__main__":
    main()
