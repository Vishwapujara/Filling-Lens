"""Day 11: ask one question, get back a structured, cited, reasoning-trace answer.

Run: python scripts/day11_grounded_qa.py
Then open http://localhost:3000 and confirm the trace appears (name "grounded-qa").
"""

from filinglens.generation.grounded_qa import answer_question


def main():
    question = "How did NVIDIA's Data Center revenue grow in fiscal year 2026?"
    print(f"Question: {question}\n")

    answer, chunks = answer_question(question, ticker="NVDA")

    print("=== Reasoning trace ===")
    print(answer.reasoning)
    print()
    print("=== Answer ===")
    print(answer.answer)
    print()
    print("=== Citations ===")
    for c in answer.citations:
        print(f"  [{c.ticker} FY{c.fiscal_year} Item {c.item}]")
    print()
    print(f"Confidence: {answer.confidence}")
    print(f"Retrieved {len(chunks)} chunks (top: {chunks[0]['chunk_id'] if chunks else 'none'})")
    print()
    print("Checkpoint: response is a valid FilingAnswer (parsed without error), has a "
          "non-empty reasoning trace, at least one citation, and the citations match "
          "the [TICKER FY ITEM] tags inline in the answer text. Then check Langfuse "
          "for the 'grounded-qa' trace.")


if __name__ == "__main__":
    main()
