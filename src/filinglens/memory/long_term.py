import uuid
from datetime import date, datetime

from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

from filinglens.generation.grounded_qa import FilingAnswer, answer_question
from filinglens.index.embedder import embed
from filinglens.index.qdrant_store import get_client
from filinglens.llm.groq_client import ask_groq

MEMORY_COLLECTION = "user_memory"
VECTOR_SIZE = 384  # bge-small-en-v1.5

EXTRACTION_PROMPT = """Question asked about {ticker}: {question}

Answer given: {answer}

In ONE sentence, what is the single most important finding from this answer that
would be useful to remember for future questions about {ticker}? Respond with ONLY
that one sentence, no preamble."""


def _ensure_memory_collection() -> None:
    client = get_client()
    if not client.collection_exists(MEMORY_COLLECTION):
        client.create_collection(
            collection_name=MEMORY_COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )


def store_finding(question: str, answer: str, ticker: str, model: str | None = None) -> str:
    """After an answer, extract the single most important finding and store it in
    long-term memory as an embedded vector, scoped to this ticker so it can be
    retrieved before a future query without re-reading the filing."""
    _ensure_memory_collection()

    prompt = EXTRACTION_PROMPT.format(ticker=ticker, question=question, answer=answer)
    kwargs = {"model": model} if model else {}
    result = ask_groq(prompt, trace_name="memory-extraction", **kwargs)
    finding = result.answer.strip()

    vector = embed([finding])[0]
    client = get_client()
    client.upsert(
        collection_name=MEMORY_COLLECTION,
        points=[
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector.tolist(),
                payload={
                    "ticker": ticker,
                    "session_date": date.today().isoformat(),
                    "source_question": question,
                    "finding": finding,
                    "stored_at": datetime.now().isoformat(),
                },
            )
        ],
    )
    return finding


def retrieve_findings(question: str, ticker: str, top_k: int = 3) -> list[str]:
    """Retrieve past findings relevant to `question`, scoped to `ticker` only — a
    finding from a different company's session should never leak into this one."""
    _ensure_memory_collection()
    client = get_client()
    query_vector = embed([question])[0]

    hits = client.query_points(
        collection_name=MEMORY_COLLECTION,
        query=query_vector.tolist(),
        query_filter=Filter(must=[FieldCondition(key="ticker", match=MatchValue(value=ticker))]),
        limit=top_k,
    ).points
    return [hit.payload["finding"] for hit in hits]


def format_memory_context(findings: list[str]) -> str | None:
    if not findings:
        return None
    return "\n".join(f"- {f}" for f in findings)


def clear_ticker_memory(ticker: str) -> None:
    """Delete all stored findings for one ticker — used to isolate independent
    simulated sessions in the Day 13 ablation experiment when the same ticker is
    reused across more than one test pair."""
    _ensure_memory_collection()
    client = get_client()
    client.delete(
        collection_name=MEMORY_COLLECTION,
        points_selector=Filter(must=[FieldCondition(key="ticker", match=MatchValue(value=ticker))]),
    )


def ask_with_memory(
    question: str, ticker: str, use_memory: bool = True, top_k: int = 5, model: str | None = None
) -> FilingAnswer:
    """One full turn of the memory-aware session flow: retrieve any relevant past
    findings for this ticker, answer with them injected as context, then store a new
    finding from this answer for future sessions. Set use_memory=False to isolate the
    generation step for the ablation experiment (Day 13)."""
    memory_context = None
    if use_memory:
        findings = retrieve_findings(question, ticker)
        memory_context = format_memory_context(findings)

    answer, _chunks = answer_question(
        question, ticker=ticker, top_k=top_k, memory_context=memory_context, model=model
    )

    if use_memory:
        store_finding(question, answer.answer, ticker, model=model)

    return answer
