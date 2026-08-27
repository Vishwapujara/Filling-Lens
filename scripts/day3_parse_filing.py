"""Day 3: parse the Day 1 filing into its 5 sections and sanity-check the output.

Run: python scripts/day3_parse_filing.py
"""

from pathlib import Path

from filinglens.config import RAW_DIR
from filinglens.ingestion.parser import parse_filing_sections

EXPECTED_KEYS = ["item1", "item1a", "item7", "item7a", "item8"]


def main():
    filing_path = next(RAW_DIR.rglob("*.htm"), None)
    if filing_path is None:
        raise FileNotFoundError("No filing found — run scripts/day1_fetch_filing.py first")

    html = filing_path.read_text(encoding="utf-8", errors="ignore")
    sections = parse_filing_sections(html)

    print(f"Parsed {filing_path.name}\n")
    missing = [key for key in EXPECTED_KEYS if key not in sections]
    if missing:
        print(f"WARNING: missing sections: {missing}\n")

    prev_end = -1
    for key in EXPECTED_KEYS:
        if key not in sections:
            continue
        s = sections[key]
        ordering_ok = s.char_start >= prev_end
        prev_end = s.char_end
        print(f"=== {key} (Item {s.item}: {s.section_title}) ===")
        print(f"chars [{s.char_start}:{s.char_end}]  length={len(s.text)}  "
              f"ordering_ok={ordering_ok}  is_reference_pointer={s.is_reference_pointer}")
        print(s.text[:200].replace("\n", " ") + "...")
        print()

    print("Checkpoint: all 5 sections present, non-empty, in increasing char order, "
          "and the printed excerpts actually look like the right section.")


if __name__ == "__main__":
    main()
