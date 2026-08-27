"""Day 2: tracer bullet. Ugly on purpose — no real parser, no real chunker yet.

Hardcode one chunk of text pulled from the filing downloaded in Day 1, embed it with
bge-small-en-v1.5, push it into Qdrant, ask one hardcoded question, retrieve the chunk,
call Groq (llama-3.3-70b-versatile) to answer it, and confirm Langfuse recorded the trace.

Run: python scripts/day2_tracer_bullet.py
Then open http://localhost:3000 and check the trace appears with token count + latency.
"""

import re
import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from qdrant_client.models import PointStruct

from filinglens.config import RAW_DIR
from filinglens.index.embedder import embed
from filinglens.index.qdrant_store import get_client
from filinglens.llm.groq_client import ask_groq
from qdrant_client.models import Distance, VectorParams


def ensure_collection(name: str, vector_size: int) -> None:
    """Day 2 uses a plain single-vector collection — dense+sparse named vectors
    (used everywhere from Day 7 onward) aren't wired up yet at this point in the plan."""
    client = get_client()
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

COLLECTION = "tracer_bullet"


def _is_readable_prose(text: str) -> bool:
    """10-K HTML embeds a large hidden inline-XBRL data blob (namespaces, fact IDs,
    dates) alongside the visible text, and a Table of Contents that also mentions
    "Item 1A. Risk Factors" without describing any actual risk. Filter both out so we
    grab a real narrative sentence."""
    if any(tok in text for tok in ("xbrli:", "iso4217", "us-gaap", "http://", "nvda:")):
        return False
    if text.count("Item ") >= 3 or "Table of Contents" in text:
        return False
    if text.count(".") < 2:
        return False
    words = text.split()
    if len(words) < 15:
        return False
    alpha_words = sum(1 for w in words if re.match(r"^[A-Za-z][A-Za-z.,;:'\"-]*$", w))
    return alpha_words / len(words) > 0.7


def find_hardcoded_chunk() -> str:
    """Pull one real paragraph out of the Day 1 filing — this stands in for a proper
    parser, which doesn't exist until Day 3."""
    filing_path = next(RAW_DIR.rglob("*.htm"), None)
    if filing_path is None:
        raise FileNotFoundError("No filing found — run scripts/day1_fetch_filing.py first")

    soup = BeautifulSoup(filing_path.read_text(encoding="utf-8", errors="ignore"), "lxml")
    for hidden in soup.find_all(style=re.compile(r"display:\s*none", re.IGNORECASE)):
        hidden.decompose()

    for tag in soup.find_all(["p", "span", "div"]):
        text = re.sub(r"\s+", " ", tag.get_text(" ", strip=True))
        if len(text) > 300 and "risk" in text.lower() and _is_readable_prose(text):
            return text
    raise ValueError("Could not find a suitable paragraph in the filing")


def main():
    chunk = find_hardcoded_chunk()
    print("=== Hardcoded chunk ===")
    print(chunk[:400] + ("..." if len(chunk) > 400 else ""))
    print()

    print("Embedding chunk with bge-small-en-v1.5...")
    chunk_vector = embed([chunk])[0]

    ensure_collection(COLLECTION, vector_size=len(chunk_vector))
    client = get_client()
    client.upsert(
        collection_name=COLLECTION,
        points=[PointStruct(id=1, vector=chunk_vector.tolist(), payload={"text": chunk})],
    )
    print(f"Pushed 1 point into Qdrant collection '{COLLECTION}'")
    print()

    question = "What risk does this filing excerpt describe, in one sentence?"
    print(f"=== Question ===\n{question}\n")

    question_vector = embed([question])[0]
    hits = client.query_points(collection_name=COLLECTION, query=question_vector.tolist(), limit=1).points
    retrieved_chunk = hits[0].payload["text"]

    prompt = (
        "Answer the question using ONLY the context below. Be concise.\n\n"
        f"Context:\n{retrieved_chunk}\n\n"
        f"Question: {question}"
    )

    print("Calling Groq (llama-3.3-70b-versatile)...")
    result = ask_groq(prompt, trace_name="day2-tracer-bullet")

    print()
    print("=== Answer ===")
    print(result.answer)
    print()
    print(f"latency={result.latency_ms:.0f}ms  input_tokens={result.input_tokens}  "
          f"output_tokens={result.output_tokens}")
    print()
    print(f"Trace URL: {result.trace_url}")
    print("Checkpoint: open the trace URL (or http://localhost:3000) and confirm it shows "
          "token count and latency.")


if __name__ == "__main__":
    main()
