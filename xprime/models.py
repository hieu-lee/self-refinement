from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from openai import OpenAI
import logging
import random

try:
    from openai import (
        APIError,
        RateLimitError,
        APITimeoutError,
        APIConnectionError,
        APIStatusError,
    )
except Exception:  # pragma: no cover - fallback if exception classes unavailable
    APIError = Exception  # type: ignore
    RateLimitError = Exception  # type: ignore
    APITimeoutError = Exception  # type: ignore
    APIConnectionError = Exception  # type: ignore
    APIStatusError = Exception  # type: ignore


logger = logging.getLogger(__name__)


PRICING_PER_MTOK = {
    "gpt-5-mini": {"input": 0.25, "output": 2.0},
    "gpt-5": {"input": 1.25, "output": 10.0},
}


@dataclass
class CompletionResult:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float


class ModelCaller:
    def __init__(
        self,
        model: str,
        reasoning_effort: str = "medium",
        verbosity: str = "medium",
        temperature: float = 0.2,
        seed: Optional[int] = None,
    ) -> None:
        # Configure a long timeout for potentially lengthy reasoning outputs (15 minutes)
        self.client = OpenAI(timeout=900.0)
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.verbosity = verbosity
        self.temperature = temperature
        self.seed = seed
        # Retry policy
        self.max_retries = 3
        self.base_backoff_s = 1.0

    def complete(self, system_prompt: str, user_prompt: str) -> CompletionResult:
        input_messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        attempt = 0
        while True:
            try:
                start = time.perf_counter()
                resp = self.client.responses.create(
                    model=self.model,
                    input=input_messages,
                    reasoning={"effort": self.reasoning_effort},
                    text={"verbosity": self.verbosity},
                )
                latency_s = time.perf_counter() - start
                text = getattr(resp, "output_text", "") or ""
                usage = getattr(resp, "usage", None)
                in_tok = getattr(usage, "input_tokens", 0) if usage else 0
                out_tok = getattr(usage, "output_tokens", 0) if usage else 0
                return CompletionResult(text=text, input_tokens=in_tok, output_tokens=out_tok, latency_s=latency_s)
            except (APITimeoutError, APIConnectionError, RateLimitError, APIError, APIStatusError) as e:
                attempt += 1
                if attempt > self.max_retries:
                    logger.error(
                        "OpenAI call failed after %d retries for model %s: %s",
                        self.max_retries,
                        self.model,
                        e,
                    )
                    raise
                backoff = self.base_backoff_s * (2 ** (attempt - 1)) + random.uniform(0.0, 0.25)
                logger.warning(
                    "Transient error on model %s (attempt %d/%d): %s; retrying in %.2fs",
                    self.model,
                    attempt,
                    self.max_retries,
                    e,
                    backoff,
                )
                time.sleep(backoff)


def estimate_cost_usd(model: str, total_input_tokens: int, total_output_tokens: int) -> float:
    p = PRICING_PER_MTOK.get(model)
    if not p:
        return 0.0
    return (total_input_tokens / 1_000_000.0) * p["input"] + (total_output_tokens / 1_000_000.0) * p["output"]


