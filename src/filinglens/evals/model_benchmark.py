"""Day 16: the ModelRunner abstraction for the two-model benchmark. A thin wrapper
around `grounded_qa.answer_question_with_metrics` that packages a model's answer
plus its token counts and latency into one comparable result — used to run
identical questions (with identical, pre-fixed retrieved context) through multiple
models and compare generation quality/cost/speed in isolation from retrieval
quality (already measured in Phase 2).
"""

from dataclasses import dataclass

from filinglens.generation.grounded_qa import answer_question_with_metrics


@dataclass
class BenchmarkResult:
    answer: str
    reasoning: str
    confidence: str
    citations: list[dict]
    input_tokens: int
    output_tokens: int
    latency_ms: float


class ModelRunner:
    """Runs one model against a question + pre-fixed set of retrieved chunks."""

    def __init__(self, model: str, label: str):
        self.model = model
        self.label = label

    def run(self, question: str, chunks: list[dict]) -> BenchmarkResult:
        answer, _chunks, result = answer_question_with_metrics(
            question, chunks=chunks, model=self.model, trace_name=f"model-benchmark-{self.label}"
        )
        return BenchmarkResult(
            answer=answer.answer,
            reasoning=answer.reasoning,
            confidence=answer.confidence,
            citations=[c.model_dump() for c in answer.citations],
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            latency_ms=result.latency_ms,
        )
