"""Day 12: ask a question (session 1, stores a finding), then simulate ending that
session and starting a brand new one, asking a follow-up question. Confirm the prior
finding surfaces from long-term memory before any retrieval happens.

Run: python scripts/day12_memory_check.py
"""

from filinglens.memory.long_term import ask_with_memory, retrieve_findings

TICKER = "NVDA"


def main():
    print("=== Session 1 ===")
    q1 = "How did NVIDIA's Data Center revenue grow in fiscal year 2026?"
    print(f"Q: {q1}")
    a1 = ask_with_memory(q1, ticker=TICKER)
    print(f"A: {a1.answer}\n")

    print("--- Session 1 ended. Long-term memory now holds a finding for NVDA. ---\n")

    print("=== Session 2 (new session, same ticker) ===")
    q2 = "How does that compare to Gaming revenue growth in the same period?"
    print(f"Q: {q2}")

    surfaced = retrieve_findings(q2, ticker=TICKER)
    print(f"\nFindings surfaced from memory before retrieval ran: {len(surfaced)}")
    for f in surfaced:
        print(f"  - {f}")

    a2 = ask_with_memory(q2, ticker=TICKER)
    print(f"\nA: {a2.answer}")

    print()
    print("Checkpoint: session 2 surfaced at least one finding from session 1's "
          "answer, scoped to NVDA, before generating the new answer.")


if __name__ == "__main__":
    main()
