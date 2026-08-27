import re
import warnings
from dataclasses import dataclass

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

HEADER_PATTERN = re.compile(r"^item\s+(\d+[a-c]?)\.?\s*[-:]?\s*(.*)$", re.IGNORECASE)
MAX_HEADER_LINE_LEN = 150

# Large banks and energy majors often file a 10-K "wrapper": Item 7/7A/8 hold only a
# one-paragraph pointer ("Reference is made to ... on pages 46-160") to the real
# narrative, which lives under differently-titled headings elsewhere in the same
# document. We can't reliably chase that reference, so we flag it instead of silently
# returning a near-empty section.
REFERENCE_POINTER_PATTERN = re.compile(
    r"reference is made to|is set forth in|incorporated by reference|appears? on pages?",
    re.IGNORECASE,
)
REFERENCE_POINTER_MAX_LEN = 700

# Canonical Item ordering, used to find whichever item actually starts next — some
# filers (e.g. Pfizer) mark an item "N/A" on a cover-page summary and never give it a
# real header anywhere else in the document, so a section's end boundary can't always
# be the very next item number; we need to walk forward to the next one that exists.
ITEM_ORDER = ["1", "1a", "1b", "1c", "2", "3", "4", "5", "6", "7", "7a", "8", "9"]

# item code -> our section key, for each section we want to extract
TARGET_STARTS = {
    "1": "item1",
    "1a": "item1a",
    "7": "item7",
    "7a": "item7a",
    "8": "item8",
}


def _next_boundary(headers: dict[str, tuple[int, str]], start_code: str, start_idx: int) -> int | None:
    for candidate_code in ITEM_ORDER[ITEM_ORDER.index(start_code) + 1 :]:
        candidate = headers.get(candidate_code)
        if candidate and candidate[0] > start_idx:
            return candidate[0]
    return None


@dataclass
class ParsedSection:
    item: str
    section_title: str
    text: str
    char_start: int
    char_end: int
    is_reference_pointer: bool = False


def _is_reference_pointer(text: str) -> bool:
    return len(text) < REFERENCE_POINTER_MAX_LEN and bool(REFERENCE_POINTER_PATTERN.search(text))


def _strip_hidden(soup: BeautifulSoup) -> None:
    """Drop content that isn't part of the readable document body:

    - Inline-XBRL filings embed a large machine-readable data blob in hidden divs.
    - Every Item number gets hyperlinked twice more: once from the Table of Contents,
      and — in filings with heavy internal cross-referencing (e.g. Pfizer's 10-K) —
      again from inline "as discussed in Item 1A. Risk Factors" citations scattered
      throughout the body. Both are same-document anchor links (href="#..."); real
      section headers are link *targets*, never link *sources*, so stripping anchor
      tags removes exactly the noise and none of the real headers.
    """
    for hidden in soup.find_all(style=re.compile(r"display:\s*none", re.IGNORECASE)):
        hidden.decompose()
    for anchor in soup.find_all("a", href=True):
        if anchor["href"].startswith("#"):
            anchor.decompose()


PAGE_MARKER_PATTERN = re.compile(r"^([\d,]+|[ivxlcdm]+|n/?a)$", re.IGNORECASE)


def _is_page_marker(line: str) -> bool:
    return bool(PAGE_MARKER_PATTERN.match(line.strip()))


def _find_first_headers(lines: list[str]) -> dict[str, tuple[int, str]]:
    """Map each item code -> (line_index, title) of its real section header.

    Filers vary in how they render repeated Item mentions: some hyperlink both the
    Table of Contents and inline cross-references (stripped in `_strip_hidden`
    already); others use plain-text ToCs and/or repeat a bare "Item 8" as a running
    page header throughout a long section, with neither wrapped in a link. Neither a
    ToC entry nor a running header ever carries real title *prose* right after it — a
    ToC line is followed by a page number or the next ToC entry, a running header by
    nothing at all — whereas a real header is always followed by its title, either on
    the same line or, if not, on the very next one. So we rank candidates: title on
    the same line beats title on the next line (checked to rule out a page number or
    another Item entry) beats bare first-occurrence as a last resort.
    """
    any_first: dict[str, tuple[int, str]] = {}
    titled_first: dict[str, tuple[int, str]] = {}
    next_line_titled_first: dict[str, tuple[int, str]] = {}

    for i, line in enumerate(lines):
        if len(line) > MAX_HEADER_LINE_LEN:
            continue
        match = HEADER_PATTERN.match(line)
        if not match:
            continue
        code = match.group(1).lower()
        title = match.group(2).strip(" .")
        next_line = lines[i + 1] if i + 1 < len(lines) else ""

        if code not in any_first:
            any_first[code] = (i, title)

        if title and code not in titled_first and not _is_page_marker(next_line):
            titled_first[code] = (i, title)

        if (
            not title
            and code not in next_line_titled_first
            and next_line
            and not _is_page_marker(next_line)
            and not HEADER_PATTERN.match(next_line)
        ):
            next_line_titled_first[code] = (i, next_line.strip(" ."))

    return {**any_first, **next_line_titled_first, **titled_first}


def parse_filing_sections(html: str) -> dict[str, ParsedSection]:
    """Extract Item 1, 1A, 7, 7A, 8 from raw 10-K HTML.

    Returns a dict keyed by our section name (item1, item1a, item7, item7a, item8).
    A missing key means that section's boundary headers couldn't be located and the
    caller should log/skip it rather than index into nothing.
    """
    soup = BeautifulSoup(html, "lxml")
    _strip_hidden(soup)
    text = soup.get_text("\n", strip=True)
    lines = [line.strip() for line in text.split("\n") if line.strip()]

    headers = _find_first_headers(lines)

    line_offsets = []
    offset = 0
    for line in lines:
        line_offsets.append(offset)
        offset += len(line) + 1  # +1 for the '\n' joiner used below
    full_text = "\n".join(lines)

    sections: dict[str, ParsedSection] = {}
    for start_code, section_key in TARGET_STARTS.items():
        if start_code not in headers:
            continue
        start_idx, title = headers[start_code]
        end_idx = _next_boundary(headers, start_code, start_idx)
        if end_idx is None:
            continue

        # Some filers split "Item 1A." and its title ("Risk Factors") across two
        # lines — fall back to the next line as the title when the header line
        # itself carried none.
        if not title and start_idx + 1 < len(lines):
            next_line = lines[start_idx + 1]
            if len(next_line) < 100 and not HEADER_PATTERN.match(next_line):
                title = next_line.strip(" .")

        char_start = line_offsets[start_idx]
        char_end = line_offsets[end_idx]
        section_text = full_text[char_start:char_end].strip()

        sections[section_key] = ParsedSection(
            item=start_code.upper(),
            section_title=title,
            text=section_text,
            char_start=char_start,
            char_end=char_end,
            is_reference_pointer=_is_reference_pointer(section_text),
        )

    return sections
