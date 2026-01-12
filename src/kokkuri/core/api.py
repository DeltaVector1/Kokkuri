"""Core API client with retry logic and batching support."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, TypeVar, Union

from openai import OpenAI
from tenacity import (
    RetryError,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)
from tqdm import tqdm

try:
    from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError
except Exception:
    APIConnectionError = Exception
    RateLimitError = Exception
    APITimeoutError = Exception
    APIStatusError = Exception


T = TypeVar("T")

# Import for type hints
try:
    from kokkuri.core.config import LoadBalancingCredentials
except Exception:
    LoadBalancingCredentials = None  # type: ignore


@retry(
    reraise=True,
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=1, max=20),
    retry=retry_if_exception_type(
        (APIConnectionError, RateLimitError, APITimeoutError, APIStatusError)
    ),
)
def _generate_completion_with_retries(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_instruction: str,
    temperature: float = 0.9,
    max_tokens: int = 2048,
    top_p: Optional[float] = None,
) -> Any:
    """Generate a completion with exponential backoff retry."""
    kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_instruction},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if top_p is not None:
        kwargs["top_p"] = top_p
    return client.chat.completions.create(**kwargs)


@retry(
    reraise=True,
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=1, max=20),
    retry=retry_if_exception_type(
        (APIConnectionError, RateLimitError, APITimeoutError, APIStatusError)
    ),
)
def _generate_completion_with_messages_retries(
    client: OpenAI,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float = 0.9,
    max_tokens: int = 2048,
    top_p: Optional[float] = None,
) -> Any:
    """Generate a completion with message history and exponential backoff retry.

    Args:
        client: OpenAI client
        model: Model name
        messages: List of message dicts with 'role' and 'content' keys
        temperature: Sampling temperature
        max_tokens: Maximum output tokens
        top_p: Top-p sampling parameter

    Returns:
        Chat completion object
    """
    kwargs = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if top_p is not None:
        kwargs["top_p"] = top_p
    return client.chat.completions.create(**kwargs)


@dataclass
class GenerationResult:
    """Result of a single generation."""

    id: str
    content: str
    completion: Any
    error: Optional[str] = None
    timestamp: Optional[str] = None


def fetch_model_name(client: OpenAI) -> Optional[str]:
    """Fetch the first available model name from the API."""
    try:
        models = client.models.list()
        if models.data:
            return models.data[0].id
    except Exception:
        pass
    return None


def create_client(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> OpenAI:
    """Create an OpenAI client with optional custom base URL."""
    if base_url:
        key = api_key or "EMPTY"
        return OpenAI(base_url=base_url, api_key=key)
    return OpenAI()


def process_items_parallel(
    items: Iterable[T],
    process_fn: Callable[[T], GenerationResult],
    *,
    batch_size: int = 8,
    max_workers: int = 4,
    desc: str = "Processing",
) -> Iterable[GenerationResult]:
    """Process items in parallel batches.

    Args:
        items: Items to process
        process_fn: Function that takes an item and returns a GenerationResult
        batch_size: Number of items to process per batch
        max_workers: Maximum concurrent requests
        desc: Description for progress bar

    Yields:
        GenerationResult objects as they complete
    """
    items_list = list(items)
    total = len(items_list)

    with tqdm(total=total, desc=desc, unit="item") as pbar:
        for i in range(0, total, batch_size):
            batch = items_list[i : i + batch_size]
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_item = {executor.submit(process_fn, item): item for item in batch}
                for future in as_completed(future_to_item):
                    result = future.result()
                    pbar.update(1)
                    yield result


def process_items_sequential(
    items: Iterable[T],
    process_fn: Callable[[T], GenerationResult],
    *,
    desc: str = "Processing",
) -> Iterable[GenerationResult]:
    """Process items sequentially.

    Args:
        items: Items to process
        process_fn: Function that takes an item and returns a GenerationResult
        desc: Description for progress bar

    Yields:
        GenerationResult objects as they complete
    """
    items_list = list(items)
    with tqdm(total=len(items_list), desc=desc, unit="item") as pbar:
        for item in items_list:
            result = process_fn(item)
            pbar.update(1)
            yield result


class GenerationContext:
    """Context for API generation with common configuration."""

    def __init__(
        self,
        model: str,
        client: OpenAI,
        system_prompt: str = "",
        temperature: float = 0.9,
        max_tokens: int = 2048,
        top_p: Optional[float] = None,
    ):
        self.model = model
        self.client = client
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p

    def generate(
        self,
        instruction: str,
    ) -> GenerationResult:
        """Generate a completion with the context's configuration.

        Args:
            instruction: User instruction prompt

        Returns:
            GenerationResult with content or error
        """
        import uuid
        from datetime import datetime

        uid = str(uuid.uuid4())

        try:
            completion = _generate_completion_with_retries(
                client=self.client,
                model=self.model,
                system_prompt=self.system_prompt,
                user_instruction=instruction,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                top_p=self.top_p,
            )
            content = completion.choices[0].message.content if completion and completion.choices else ""
            return GenerationResult(
                id=uid,
                content=content,
                completion=completion,
                timestamp=datetime.utcnow().isoformat() + "Z",
            )
        except RetryError as exc:
            return GenerationResult(
                id=uid,
                content="",
                completion=None,
                error=f"generation failed after retries: {exc}",
                timestamp=datetime.utcnow().isoformat() + "Z",
            )


class LoadBalancingGenerationContext:
    """Context for API generation with load balancing across multiple API keys."""

    def __init__(
        self,
        creds: Union["LoadBalancingCredentials", Any],  # LoadBalancingCredentials
        system_prompt: str = "",
        temperature: float = 0.9,
        max_tokens: int = 2048,
        top_p: Optional[float] = None,
    ):
        """Initialize with load balancing credentials.

        Args:
            creds: LoadBalancingCredentials instance
            system_prompt: System prompt for generation
            temperature: Sampling temperature
            max_tokens: Maximum output tokens
            top_p: Top-p sampling parameter
        """
        self.creds = creds
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self._clients: Dict[str, OpenAI] = {}
        self._no_key_client: Optional[OpenAI] = None

    def _get_client(self, api_key: Optional[str]) -> OpenAI:
        """Get or create a client for the given API key.

        Args:
            api_key: API key to get/create client for, or None for no-key auth

        Returns:
            OpenAI client instance
        """
        if api_key is None:
            # No authentication - use empty string for api_key
            # Some APIs don't require authentication and will ignore this
            if self._no_key_client is None:
                self._no_key_client = OpenAI(
                    base_url=self.creds.base_url,
                    api_key="",  # Empty string for APIs that don't require auth
                )
            return self._no_key_client

        if api_key not in self._clients:
            self._clients[api_key] = OpenAI(
                base_url=self.creds.base_url,
                api_key=api_key,
            )
        return self._clients[api_key]

    def generate(
        self,
        instruction: str,
    ) -> GenerationResult:
        """Generate a completion with load-balanced API key selection.

        Args:
            instruction: User instruction prompt

        Returns:
            GenerationResult with content or error
        """
        import uuid
        from datetime import datetime

        uid = str(uuid.uuid4())

        # Get next API key (with load balancing and rate limiting)
        api_key = self.creds.get_next_key()
        client = self._get_client(api_key)

        try:
            completion = _generate_completion_with_retries(
                client=client,
                model=self.creds.model,
                system_prompt=self.system_prompt,
                user_instruction=instruction,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                top_p=self.top_p,
            )
            content = completion.choices[0].message.content if completion and completion.choices else ""
            return GenerationResult(
                id=uid,
                content=content,
                completion=completion,
                timestamp=datetime.utcnow().isoformat() + "Z",
            )
        except RetryError as exc:
            return GenerationResult(
                id=uid,
                content="",
                completion=None,
                error=f"generation failed after retries: {exc}",
                timestamp=datetime.utcnow().isoformat() + "Z",
            )

    def generate_conversation(
        self,
        messages: List[Dict[str, str]],
    ) -> GenerationResult:
        """Generate a completion with conversation history.

        The messages should be a list of dicts with 'role' and 'content' keys.
        The system prompt will be prepended if not already present.

        Args:
            messages: List of message dicts with 'role' and 'content' keys

        Returns:
            GenerationResult with content or error
        """
        import uuid
        from datetime import datetime

        uid = str(uuid.uuid4())

        # Get next API key (with load balancing and rate limiting)
        api_key = self.creds.get_next_key()
        client = self._get_client(api_key)

        # Prepend system prompt if not already in messages
        final_messages = list(messages)
        if not final_messages or final_messages[0].get("role") != "system":
            final_messages = [{"role": "system", "content": self.system_prompt}] + final_messages

        try:
            completion = _generate_completion_with_messages_retries(
                client=client,
                model=self.creds.model,
                messages=final_messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                top_p=self.top_p,
            )
            content = completion.choices[0].message.content if completion and completion.choices else ""
            return GenerationResult(
                id=uid,
                content=content,
                completion=completion,
                timestamp=datetime.utcnow().isoformat() + "Z",
            )
        except RetryError as exc:
            return GenerationResult(
                id=uid,
                content="",
                completion=None,
                error=f"generation failed after retries: {exc}",
                timestamp=datetime.utcnow().isoformat() + "Z",
            )
