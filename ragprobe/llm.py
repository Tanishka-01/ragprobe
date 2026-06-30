"""Shared Groq client with token-bucket rate limiting and tenacity retry."""
from __future__ import annotations

import os
import time

from aiolimiter import AsyncLimiter  # type: ignore
from tenacity import retry, stop_after_attempt, wait_random_exponential  # type: ignore

_DEFAULT_MODEL = "llama-3.3-70b-versatile"

# Public: CLI reads this to compute ETA estimates.
# Override via GROQ_RPM env var (e.g. set higher on paid tier).
RATE_LIMIT_RPM: int = int(os.environ.get("GROQ_RPM", "25"))

_client = None
_limiter: AsyncLimiter | None = None
_last_wait_msg: float = 0.0   # monotonic timestamp of last "waiting" print

# Cumulative token counters — updated by groq_complete after each API call.
# Read via get_token_usage(); reset via reset_token_usage().
_prompt_tokens: int = 0
_completion_tokens: int = 0


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _get_client():
    """Return a cached AsyncGroq instance (initialized on first call)."""
    global _client
    if _client is None:
        from groq import AsyncGroq  # type: ignore

        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY environment variable is not set.\n"
                "Get a free key at https://console.groq.com and export it:\n"
                "  $env:GROQ_API_KEY = 'gsk_...'"
            )
        _client = AsyncGroq(api_key=api_key)
    return _client


def _get_limiter() -> AsyncLimiter:
    """Return the global token-bucket limiter (one per process).

    The bucket is pre-filled to max capacity so the first burst of up to
    RATE_LIMIT_RPM calls goes out immediately (matching no-limiter behaviour).
    Subsequent calls are throttled to RATE_LIMIT_RPM per minute.
    """
    global _limiter
    if _limiter is None:
        _limiter = AsyncLimiter(RATE_LIMIT_RPM, 60)
        _limiter._level = float(RATE_LIMIT_RPM)  # pre-fill bucket
    return _limiter


async def _acquire_with_notice() -> None:
    """Acquire one rate-limit token; print a notice when we have to wait.

    asyncio is single-threaded, so the has_capacity() check and the print
    are atomic — no coroutine switch happens between them.  The debounce
    (_last_wait_msg) ensures at most one message every 3 seconds even when
    many questions are queued simultaneously.
    """
    global _last_wait_msg
    limiter = _get_limiter()
    if not limiter.has_capacity():
        now = time.monotonic()
        if now - _last_wait_msg > 3.0:
            _last_wait_msg = now
            from rich.console import Console
            Console().print(
                f"[dim]  [rate limiter] Pacing to {RATE_LIMIT_RPM} req/min"
                " — waiting for token bucket...[/dim]"
            )
    async with limiter:
        pass  # token acquired; proceed to API call


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def default_model() -> str:
    """Return the active Groq model from GROQ_MODEL env var or the built-in default."""
    return os.environ.get("GROQ_MODEL", _DEFAULT_MODEL)


def get_token_usage() -> dict[str, int]:
    """Return cumulative token counts across all groq_complete calls this process."""
    return {
        "prompt_tokens": _prompt_tokens,
        "completion_tokens": _completion_tokens,
        "total_tokens": _prompt_tokens + _completion_tokens,
    }


def reset_token_usage() -> None:
    """Reset the cumulative token counters to zero."""
    global _prompt_tokens, _completion_tokens
    _prompt_tokens = 0
    _completion_tokens = 0


@retry(
    stop=stop_after_attempt(6),
    wait=wait_random_exponential(multiplier=1, min=12, max=60),
    reraise=True,
)
async def groq_complete(
    user_prompt: str,
    system_prompt: str = "",
    model: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 1_024,
) -> str:
    """Async Groq chat completion with proactive rate limiting + retry.

    Every call (including retry attempts) acquires one token from the global
    25 req/min bucket *before* hitting the API.  If the bucket is empty the
    call waits here — never reaching Groq until a slot opens.

    Retries up to 3 times on API errors (2 s → 4 s → 30 s backoff).
    Token counts are accumulated in module-level counters; read with
    get_token_usage().
    """
    global _prompt_tokens, _completion_tokens

    await _acquire_with_notice()   # proactive throttle — blocks if needed

    if model is None:
        model = default_model()

    messages: list[dict] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    resp = await _get_client().chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    if resp.usage:
        _prompt_tokens += resp.usage.prompt_tokens or 0
        _completion_tokens += resp.usage.completion_tokens or 0

    return resp.choices[0].message.content
