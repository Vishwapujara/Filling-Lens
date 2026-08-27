"""Day 1: fetch NVIDIA's most recent 10-K from EDGAR and save it to disk.

Run: python scripts/day1_fetch_filing.py
"""

import logging

from filinglens.edgar.client import EdgarClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main():
    client = EdgarClient()
    filings = client.list_filings("NVDA", form="10-K", limit=1)
    if not filings:
        raise SystemExit("No 10-K filings found for NVDA")

    filing = filings[0]
    print(f"Found NVDA 10-K: filed {filing['filing_date']}, fiscal year {filing['fiscal_year']}")

    path = client.download_filing("NVDA", filing)
    size_kb = path.stat().st_size / 1024
    print(f"Saved to {path} ({size_kb:.0f} KB)")


if __name__ == "__main__":
    main()
