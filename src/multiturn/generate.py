from typing import Optional

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type


# Broadly retry on transient OpenAI exceptions
try:
    from openai import APIConnectionError, RateLimitError, APITimeoutError, APIStatusError
except Exception:  # pragma: no cover - SDK differences
    APIConnectionError = Exception
    RateLimitError = Exception
    APITimeoutError = Exception
    APIStatusError = Exception


@retry(
    reraise=True,
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=1, max=20),
    retry=retry_if_exception_type((APIConnectionError, RateLimitError, APITimeoutError, APIStatusError)),
)
def generate_completion_with_retries(
    *,
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_instruction: str,
    temperature: float = 0.9,
    max_output_tokens: int = 2048,
):
    return client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_instruction},
        ],
        temperature=temperature,
        max_tokens=max_output_tokens,
    )


