"""
Shared LLM invocation with retry and configurable temperature/max_tokens.
Retries on transient failures (rate limit, connection) so the pipeline does not crash.
"""
from __future__ import annotations

import time
from typing import Any

# Errors that are worth retrying
RETRYABLE = ("APIConnectionError", "RateLimitError", "APITimeoutError", "ConnectionError", "TimeoutError")


def llm_call(
    client: Any,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.1,
    max_tokens: int = 2048,
    max_retries: int = 3,
) -> str:
    """Call chat completion with retries. Returns content of first choice or empty string on failure."""
    last_err = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            choice = resp.choices[0] if resp.choices else None
            if not choice or not getattr(choice, "message", None):
                return ""
            return getattr(choice.message, "content", "") or ""
        except Exception as e:
            last_err = e
            if attempt == max_retries - 1:
                raise
            if type(e).__name__ not in RETRYABLE and not getattr(e, "should_retry", False):
                raise
            time.sleep(1 * (2 ** attempt))
    return ""
