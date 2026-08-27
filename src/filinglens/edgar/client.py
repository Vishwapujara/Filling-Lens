import logging
from pathlib import Path

import requests

from filinglens.config import RAW_DIR, SEC_USER_AGENT
from filinglens.edgar.rate_limiter import RateLimiter

logger = logging.getLogger(__name__)

TICKER_LOOKUP_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SUBMISSIONS_SHARD_URL = "https://data.sec.gov/submissions/{shard_name}"
ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession_nodash}/{primary_doc}"

# SEC's company_tickers.json occasionally maps a ticker to a newly-created successor
# CIK after a corporate restructuring (e.g. reincorporation into a new holding entity),
# which has no filing history yet — the real 10-Ks stay under the original CIK.
# XOM was reassigned this way; override until SEC's mapping catches up.
TICKER_CIK_OVERRIDES = {
    "XOM": 34088,
}


class EdgarClient:
    """Thin client over SEC EDGAR's public JSON APIs, rate-limited to the 10 req/sec fair-access cap."""

    def __init__(self, user_agent: str | None = None, max_per_second: int = 10):
        user_agent = user_agent or SEC_USER_AGENT
        if not user_agent or "example.com" in user_agent:
            raise ValueError(
                "Set SEC_USER_AGENT in .env to 'Your Name your.real.email@domain.com' — "
                "SEC blocks requests without a declared, real User-Agent."
            )
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self._limiter = RateLimiter(max_per_second=max_per_second)
        self._ticker_to_cik: dict[str, int] | None = None

    def _get(self, url: str, **kwargs) -> requests.Response:
        self._limiter.wait()
        resp = self._session.get(url, timeout=30, **kwargs)
        resp.raise_for_status()
        return resp

    def _load_ticker_map(self) -> dict[str, int]:
        if self._ticker_to_cik is None:
            data = self._get(TICKER_LOOKUP_URL).json()
            self._ticker_to_cik = {row["ticker"].upper(): row["cik_str"] for row in data.values()}
        return self._ticker_to_cik

    def get_cik(self, ticker: str) -> int:
        ticker = ticker.upper()
        if ticker in TICKER_CIK_OVERRIDES:
            return TICKER_CIK_OVERRIDES[ticker]
        mapping = self._load_ticker_map()
        cik = mapping.get(ticker)
        if cik is None:
            raise KeyError(f"Unknown ticker: {ticker}")
        return cik

    def get_submissions(self, ticker: str) -> dict:
        cik = self.get_cik(ticker)
        return self._get(SUBMISSIONS_URL.format(cik=cik)).json()

    @staticmethod
    def _extract_matches(filings_block: dict, form: str) -> list[dict]:
        results = []
        for i, filing_form in enumerate(filings_block["form"]):
            if filing_form != form:
                continue
            results.append(
                {
                    "accession_number": filings_block["accessionNumber"][i],
                    "filing_date": filings_block["filingDate"][i],
                    "report_date": filings_block["reportDate"][i],
                    "primary_document": filings_block["primaryDocument"][i],
                    "fiscal_year": filings_block["reportDate"][i][:4],
                }
            )
        return results

    def list_filings(self, ticker: str, form: str = "10-K", limit: int | None = None) -> list[dict]:
        """Return metadata for a company's filings of the given form, most recent first.

        High filing-volume issuers (e.g. large banks with constant Form 4 / debt shelf
        activity) push older 10-Ks out of the `recent` window in the submissions JSON;
        SEC pages that history into separate shard files listed under `filings.files`,
        newest-first. Page through those too until `limit` is satisfied.
        """
        submissions = self.get_submissions(ticker)
        results = self._extract_matches(submissions["filings"]["recent"], form)

        shard_index = 0
        shards = submissions["filings"].get("files", [])
        while (limit is None or len(results) < limit) and shard_index < len(shards):
            shard = shards[shard_index]
            shard_data = self._get(SUBMISSIONS_SHARD_URL.format(shard_name=shard["name"])).json()
            results.extend(self._extract_matches(shard_data, form))
            shard_index += 1

        if limit:
            results = results[:limit]
        return results

    def filing_document_url(self, ticker: str, filing: dict) -> str:
        cik = self.get_cik(ticker)
        accession_nodash = filing["accession_number"].replace("-", "")
        return ARCHIVES_URL.format(cik=cik, accession_nodash=accession_nodash, primary_doc=filing["primary_document"])

    def download_filing(self, ticker: str, filing: dict, out_dir: Path | None = None) -> Path:
        out_dir = out_dir or (RAW_DIR / ticker.upper())
        out_dir.mkdir(parents=True, exist_ok=True)

        url = self.filing_document_url(ticker, filing)
        out_path = out_dir / f"{filing['fiscal_year']}_{filing['accession_number']}.htm"

        if out_path.exists():
            logger.info("Already have %s, skipping download", out_path)
            return out_path

        logger.info("Downloading %s -> %s", url, out_path)
        resp = self._get(url)
        out_path.write_bytes(resp.content)
        return out_path
