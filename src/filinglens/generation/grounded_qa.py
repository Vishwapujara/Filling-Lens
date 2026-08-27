import json
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ValidationError

from filinglens.index.retriever import retrieve
from filinglens.llm.groq_client import GenerationResult, ask_groq_messages, strip_think_tags

PROMPT_PATH = Path(__file__).parent / "prompts" / "simple_qa.yaml"

_prompt_configs: dict[Path, dict] = {}


def _load_prompt_config(path: Path = PROMPT_PATH) -> dict:
    if path not in _prompt_configs:
        with path.open(encoding="utf-8") as f:
            _prompt_configs[path] = yaml.safe_load(f)
    return _prompt_configs[path]


class Citation(BaseModel):
    ticker: str
    fiscal_year: str
    item: str


class FilingAnswer(BaseModel):
    reasoning: str
    answer: str
    citations: list[Citation]
    confidence: Literal["high", "medium", "low"]


def _format_context(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[{c['ticker']} FY{c['fiscal_year']} Item {c['item']}]: {c['text']}" for c in chunks
    )


def _extract_json(text: str) -> dict | None:
    text = strip_think_tags(text)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def _parse_error_answer(raw_text: str) -> FilingAnswer:
    """Never pass unparsed model output to the user — return a structured error
    they can handle the same way as any other FilingAnswer."""
    return FilingAnswer(
        reasoning=f"The model's response could not be parsed into a valid structured answer after a retry. Raw output began with: {raw_text[:200]!r}",
        answer="Sorry, I couldn't generate a valid structured response to this question. Please try rephrasing it.",
        citations=[],
        confidence="low",
    )


def _generate_answer(
    question: str,
    ticker: str | None = None,
    top_k: int = 5,
    memory_context: str | None = None,
    model: str | None = None,
    chunks: list[dict] | None = None,
    prompt_path: Path = PROMPT_PATH,
    trace_name: str = "grounded-qa",
) -> tuple[FilingAnswer, list[dict], GenerationResult]:
    config = _load_prompt_config(prompt_path)
    system_prompt = config["system_prompt"]

    if chunks is None:
        filters = {"ticker": ticker} if ticker else None
        chunks = retrieve(question, filters=filters, top_k=top_k)
    context = _format_context(chunks)

    user_content = ""
    if memory_context:
        user_content += f"From previous sessions about this company:\n{memory_context}\n\n"
    user_content += f"Context:\n{context}\n\nQuestion: {question}"

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

    kwargs = {"model": model} if model else {}
    for attempt in range(2):
        result = ask_groq_messages(messages, trace_name=trace_name, **kwargs)
        parsed = _extract_json(result.answer)
        if parsed is not None:
            try:
                return FilingAnswer(**parsed), chunks, result
            except ValidationError:
                pass
        # retry once with a stricter reminder appended
        messages = messages + [
            {"role": "assistant", "content": result.answer},
            {"role": "user", "content": "That response did not match the required JSON schema. "
                                         "Respond with ONLY the JSON object, no other text."},
        ]

    return _parse_error_answer(result.answer), chunks, result


def answer_question(
    question: str,
    ticker: str | None = None,
    top_k: int = 5,
    memory_context: str | None = None,
    model: str | None = None,
    chunks: list[dict] | None = None,
    prompt_path: Path = PROMPT_PATH,
    trace_name: str = "grounded-qa",
) -> tuple[FilingAnswer, list[dict]]:
    """Retrieve context for `question`, ask Groq for a grounded, cited, structured
    answer, and validate the response against FilingAnswer. Retries once on a parse
    failure; on a second failure, returns a structured error rather than raw text.

    `memory_context` (wired up in Day 12) is injected as a prior-findings note before
    the question, letting a follow-up question benefit from past sessions' findings
    about this ticker without re-retrieving the filing.

    `chunks`, if given, skips retrieval and answers against that context instead —
    used by the Day 14 citation-enforcement ablation to compare two prompt variants
    on identical retrieved context without paying for the ~25s rerank twice.
    `prompt_path` picks which system-prompt YAML to load (default: the citation-
    enforcing production prompt).

    Returns (answer, retrieved_chunks) — the chunks are returned too so the caller
    can log/extract a memory finding without a second retrieval call. Use
    `answer_question_with_metrics` instead if you also need token counts/latency
    (Day 16's model benchmark)."""
    answer, chunks, _result = _generate_answer(
        question, ticker, top_k, memory_context, model, chunks, prompt_path, trace_name
    )
    return answer, chunks


def answer_question_with_metrics(
    question: str,
    ticker: str | None = None,
    top_k: int = 5,
    memory_context: str | None = None,
    model: str | None = None,
    chunks: list[dict] | None = None,
    prompt_path: Path = PROMPT_PATH,
    trace_name: str = "grounded-qa",
) -> tuple[FilingAnswer, list[dict], GenerationResult]:
    """Same as `answer_question`, but also returns the raw `GenerationResult`
    (token counts, latency_ms) from the call that ultimately parsed successfully —
    needed for Day 16's cost/latency model benchmark, which every other caller of
    `answer_question` doesn't need."""
    return _generate_answer(question, ticker, top_k, memory_context, model, chunks, prompt_path, trace_name)
