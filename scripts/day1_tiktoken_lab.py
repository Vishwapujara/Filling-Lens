"""Day 1 mini-lab (~30 min): run tiktoken on a real paragraph from the filing and see why
"$26,974 million" becomes multiple tokens. This is why chunk size is measured in tokens,
not characters.

Run: python scripts/day1_tiktoken_lab.py
"""

import re
import warnings

import tiktoken
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from filinglens.config import RAW_DIR

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# A real financial figure: either comma-grouped thousands ("$26,974") or a decimal
# amount in million/billion prose form ("$60.9 billion") — not an incidental
# "$0.001 par value" match.
DOLLAR_PATTERN = re.compile(
    r"\$\d{1,3}(?:,\d{3})+(?:\.\d+)?|\$\d+(?:\.\d+)?\s*(?:million|billion)", re.IGNORECASE
)


def find_filing() -> str:
    for path in RAW_DIR.rglob("*.htm"):
        return path.read_text(encoding="utf-8", errors="ignore")
    raise FileNotFoundError("No filing found in data/raw — run scripts/day1_fetch_filing.py first")


def find_paragraph_with_dollar_amount(text: str) -> tuple[str, str]:
    soup = BeautifulSoup(text, "lxml")
    full_text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True))

    for match in DOLLAR_PATTERN.finditer(full_text):
        start = max(0, match.start() - 150)
        end = min(len(full_text), match.end() + 150)
        candidate = full_text[start:end].strip()
        if 80 < len(candidate) < 400:
            return candidate, match.group(0)
    raise ValueError("Could not find a paragraph with a dollar figure in this filing")


def main():
    raw_html = find_filing()
    paragraph, dollar_amount = find_paragraph_with_dollar_amount(raw_html)

    enc = tiktoken.get_encoding("cl100k_base")

    print("=== Paragraph ===")
    print(paragraph)
    print()

    para_tokens = enc.encode(paragraph)
    print(f"Paragraph: {len(paragraph)} chars -> {len(para_tokens)} tokens "
          f"({len(paragraph) / len(para_tokens):.1f} chars/token)")
    print()

    print(f"=== Dollar amount found: '{dollar_amount}' ===")
    amount_tokens = enc.encode(dollar_amount)
    print(f"'{dollar_amount}' -> {len(amount_tokens)} tokens:")
    for t in amount_tokens:
        print(f"  {t:>6}  {enc.decode([t])!r}")

    print()
    print("=== Why this matters ===")
    print("Chunk size limits (e.g. 512 tokens) are enforced in token count, not character count.")
    print("A number like this dollar figure gets split into several sub-word tokens because")
    print("digit groups, commas, and the '$' symbol are not single vocabulary entries in the")
    print("tokenizer — so dense numeric text (financial statements) burns through the token")
    print("budget faster than prose of the same character length.")


if __name__ == "__main__":
    main()
