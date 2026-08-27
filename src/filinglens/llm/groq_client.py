import concurrent.futures
import re
import time
from dataclasses import dataclass

import httpx
from groq import APIConnectionError, APITimeoutError, Groq, RateLimitError
from langfuse import Langfuse

from filinglens.config import GROQ_API_KEY, LANGFUSE_HOST, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY

DEFAULT_MODEL = "llama-3.3-70b-versatile"
MAX_RATE_LIMIT_RETRIES = 5
MAX_TIMEOUT_RETRIES = 3
REQUEST_TIMEOUT_S = 90.0

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think_tags(text: str) -> str:
    """Reasoning models (Qwen3, DeepSeek-R1-distill — the Day 16/17 benchmark model)
    wrap their chain-of-thought in <think>...</think> before the actual output. A
    naive `re.search(r"\\{.*\\}", text, re.DOTALL)` for the answer JSON greedily spans
    from the first '{' anywhere in that reasoning block to the last '}' in the whole
    response, capturing garbage instead of the real answer. Every JSON-extraction
    helper must strip this out first."""
    return _THINK_TAG_RE.sub("", text).strip()

_groq_client: Groq | None = None
_langfuse_client: Langfuse | None = None


def _get_groq_client() -> Groq:
    global _groq_client
    if _groq_client is None:
        if not GROQ_API_KEY:
            raise ValueError("Set GROQ_API_KEY in .env")
        # No timeout was set here originally, which let a single hung request block
        # the whole run forever with no error and no rate-limit message. A bare
        # `timeout=REQUEST_TIMEOUT_S` float alone did NOT fix it — the Day 16
        # benchmark hung on the exact same question 3 separate times, always after
        # ~26 prior successful calls on each model, which points at a stale reused
        # keep-alive connection in httpx's pool rather than random flakiness (a
        # connection silently dropped by a server/proxy without a clean FIN/RST
        # leaves the client waiting forever on that specific socket even with a read
        # timeout configured, if the hang is in establishing/reusing the connection
        # rather than reading its response). Passing an explicit httpx.Client with
        # keep-alive connection reuse disabled forces a fresh connection per request,
        # which avoids this class of hang entirely; the explicit httpx.Timeout is a
        # second, independent safety net on top of that.
        http_client = httpx.Client(
            timeout=httpx.Timeout(REQUEST_TIMEOUT_S, connect=10.0),
            limits=httpx.Limits(max_keepalive_connections=0),
        )
        _groq_client = Groq(api_key=GROQ_API_KEY, timeout=REQUEST_TIMEOUT_S, http_client=http_client)
    return _groq_client


def _get_langfuse_client() -> Langfuse:
    global _langfuse_client
    if _langfuse_client is None:
        if not (LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY):
            raise ValueError(
                "Set LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY in .env — create a project "
                f"at {LANGFUSE_HOST} first, then copy its API keys."
            )
        _langfuse_client = Langfuse(
            public_key=LANGFUSE_PUBLIC_KEY,
            secret_key=LANGFUSE_SECRET_KEY,
            host=LANGFUSE_HOST,
        )
    return _langfuse_client


_RETRY_AFTER_RE = re.compile(r"try again in (?:(\d+)m)?(\d+(?:\.\d+)?)s")

# httpx's own configured timeouts (see _get_groq_client above) turned out not to be
# a reliable bound on this network — Day 16's benchmark hung for 20-30+ minutes on
# two DIFFERENT questions even with an explicit httpx.Timeout and keep-alive
# disabled, with near-zero CPU the whole time (a truly stuck low-level connection,
# not slow processing). A thread-level wall-clock kill via `future.result(timeout=)`
# is independent of whatever httpx/the socket layer is doing, so it's a hard
# guarantee rather than a second hope. Cost: a stuck call's background thread is
# leaked (Python can't forcibly kill a thread) — acceptable since this triggers
# rarely and the pool has headroom.
_executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)


def _create_with_rate_limit_retry(client: Groq, kwargs: dict):
    """Groq's free tier enforces a tight tokens-per-minute cap that a burst of calls
    (e.g. the Day 13 memory ablation) can trip every pair or two. The 429 body names
    the exact wait before the per-minute window frees back up, so retrying after that
    (plus a small buffer) clears on the next attempt instead of crashing the run.

    Also retries on a request timeout (bounded by REQUEST_TIMEOUT_S, enforced twice:
    httpx's own timeout AND a hard thread-level wall-clock kill) — a single stalled
    connection with no error and no rate-limit message otherwise hangs the whole run
    indefinitely, as it did repeatedly on Day 16's benchmark."""
    timeout_attempts = 0
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        try:
            future = _executor.submit(client.chat.completions.create, **kwargs)
            try:
                return future.result(timeout=REQUEST_TIMEOUT_S)
            except concurrent.futures.TimeoutError:
                raise TimeoutError(f"Groq request exceeded hard {REQUEST_TIMEOUT_S}s wall-clock bound") from None
        except RateLimitError as e:
            if attempt == MAX_RATE_LIMIT_RETRIES:
                raise
            match = _RETRY_AFTER_RE.search(str(e))
            if match:
                minutes = float(match.group(1)) if match.group(1) else 0.0
                wait_s = minutes * 60 + float(match.group(2)) + 0.5
            else:
                wait_s = 2.0 * (attempt + 1)
            time.sleep(wait_s)
        except (APITimeoutError, TimeoutError):
            timeout_attempts += 1
            if timeout_attempts > MAX_TIMEOUT_RETRIES:
                raise
            print(f"  [groq_client] request timed out after {REQUEST_TIMEOUT_S}s, "
                  f"retrying (attempt {timeout_attempts}/{MAX_TIMEOUT_RETRIES})")


@dataclass
class GenerationResult:
    answer: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    trace_url: str | None


LANGFUSE_TIMEOUT_S = 15.0


def _best_effort(func, *args, **kwargs):
    """Run a Langfuse call with a hard timeout, swallowing any failure. Langfuse's
    background sender thread accumulates state across a long-running process, and
    Day 16's benchmark showed it can eventually stall for many minutes with zero CPU
    usage on the ~28th call of a run (a fresh process retries the identical call in
    ~2s every time — confirming it's process-lifetime state, not the call itself).
    Since Langfuse is observability, not part of the actual benchmark data (answer,
    tokens, latency are captured independently below), a stuck or failed trace call
    must never block or crash the pipeline that depends on it."""
    try:
        future = _executor.submit(func, *args, **kwargs)
        return future.result(timeout=LANGFUSE_TIMEOUT_S)
    except Exception as e:
        print(f"  [groq_client] Langfuse call failed/timed out ({type(e).__name__}), continuing without it")
        return None


def ask_groq_messages(
    messages: list[dict],
    *,
    trace_name: str = "tracer-bullet",
    model: str = DEFAULT_MODEL,
    temperature: float | None = None,
) -> GenerationResult:
    """Call Groq with a full chat message list (system/user/assistant turns) and log
    the call to Langfuse with token usage and latency. Use this over `ask_groq` when
    you need a system prompt and/or multi-turn few-shot examples rather than a single
    user string."""
    client = _get_groq_client()
    langfuse = _get_langfuse_client()

    trace_input = messages
    trace = _best_effort(langfuse.trace, name=trace_name, input=trace_input)

    kwargs = {"model": model, "messages": messages}
    if temperature is not None:
        kwargs["temperature"] = temperature

    start = time.perf_counter()
    response = _create_with_rate_limit_retry(client, kwargs)
    latency_ms = (time.perf_counter() - start) * 1000

    answer = response.choices[0].message.content
    usage = response.usage
    input_tokens = usage.prompt_tokens if usage else 0
    output_tokens = usage.completion_tokens if usage else 0

    trace_url = None
    if trace is not None:
        _best_effort(
            trace.generation,
            name="groq-generate",
            model=model,
            input=trace_input,
            output=answer,
            usage_details={"input": input_tokens, "output": output_tokens},
            metadata={"latency_ms": latency_ms},
        )
        _best_effort(trace.update, output=answer)
        trace_url = _best_effort(trace.get_trace_url)
        _best_effort(langfuse.flush)

    return GenerationResult(
        answer=answer,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        trace_url=trace_url,
    )


def ask_groq(
    prompt: str,
    *,
    trace_name: str = "tracer-bullet",
    model: str = DEFAULT_MODEL,
) -> GenerationResult:
    """Call Groq with a single user-turn prompt (no system prompt). Kept for the Day 2
    tracer bullet and other simple single-shot calls; use `ask_groq_messages` for
    anything needing a system prompt or few-shot turns."""
    return ask_groq_messages([{"role": "user", "content": prompt}], trace_name=trace_name, model=model)
