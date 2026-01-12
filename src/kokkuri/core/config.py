"""Configuration utilities for API credentials and styles."""

import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class ApiKeyConfig:
    """Configuration for a single API key."""

    key: str
    weight: int = 1
    rate_limit_rpm: Optional[int] = None


@dataclass
class ApiEndpoint:
    """API endpoint configuration with multiple keys and load balancing."""

    name: str
    base_url: str
    model: Optional[str] = None
    auto_detect_model: bool = False
    keys: List[ApiKeyConfig] = field(default_factory=list)

    def __post_init__(self):
        """Normalize keys list to ApiKeyConfig objects."""
        normalized_keys = []
        for key_config in self.keys:
            if isinstance(key_config, str):
                normalized_keys.append(ApiKeyConfig(key=key_config, weight=1))
            elif isinstance(key_config, dict):
                key = key_config.get("key", "")
                weight = key_config.get("weight", 1)
                rate_limit = key_config.get("rate_limit_rpm")
                normalized_keys.append(ApiKeyConfig(key=key, weight=weight, rate_limit_rpm=rate_limit))
            elif isinstance(key_config, ApiKeyConfig):
                normalized_keys.append(key_config)
        self.keys = normalized_keys


@dataclass
class ApiKeyState:
    """Runtime state for an API key."""

    key: str
    weight: int
    rate_limit_rpm: Optional[int] = None
    request_count: int = 0
    last_reset_time: float = 0.0
    rate_limit_wait_until: float = 0.0


class LoadBalancingCredentials:
    """Manages multiple API keys with load balancing and rate limiting."""

    def __init__(
        self,
        endpoint: ApiEndpoint,
    ):
        """Initialize load balancing credentials.

        Args:
            endpoint: ApiEndpoint configuration
        """
        self.endpoint = endpoint
        self._lock = threading.Lock()
        self._key_states: List[ApiKeyState] = []
        self._current_index = 0
        self._detected_model: Optional[str] = None
        self._no_keys = not endpoint.keys

        # Initialize key states (only if keys are provided)
        if not self._no_keys:
            for key_config in endpoint.keys:
                self._key_states.append(ApiKeyState(
                    key=key_config.key,
                    weight=key_config.weight,
                    rate_limit_rpm=key_config.rate_limit_rpm,
                    last_reset_time=time.time(),
                ))

    @property
    def has_keys(self) -> bool:
        """Check if this endpoint has API keys configured."""
        return not self._no_keys

    def get_next_key(self) -> Optional[str]:
        """Get the next API key using weighted round-robin with rate limit awareness.

        Returns:
            API key to use for the next request, or None if no keys configured
        """
        if self._no_keys:
            return None

        with self._lock:
            now = time.time()

            # Reset request counts for rate-limited keys if a minute has passed
            for state in self._key_states:
                if state.rate_limit_rpm and now - state.last_reset_time >= 60:
                    state.request_count = 0
                    state.last_reset_time = now

            # Find available keys (not rate limited)
            available_keys = []
            for state in self._key_states:
                if state.rate_limit_rpm is None:
                    # No rate limit
                    available_keys.append(state)
                elif state.request_count < state.rate_limit_rpm:
                    # Under rate limit
                    available_keys.append(state)

            if not available_keys:
                # All keys rate limited, wait for the one that will be available first
                min_wait = min(s.rate_limit_wait_until for s in self._key_states)
                wait_time = max(0, min_wait - now)
                if wait_time > 0:
                    time.sleep(wait_time)

                # Reset and retry
                for state in self._key_states:
                    if state.rate_limit_rpm and now - state.last_reset_time >= 60:
                        state.request_count = 0
                        state.last_reset_time = now
                available_keys = self._key_states

            # Weighted selection among available keys
            total_weight = sum(k.weight for k in available_keys)
            if total_weight == 0:
                # Fallback to first available
                selected = available_keys[0]
            else:
                import random
                r = random.uniform(0, total_weight)
                cumulative = 0
                selected = available_keys[0]
                for key_state in available_keys:
                    cumulative += key_state.weight
                    if r <= cumulative:
                        selected = key_state
                        break

            # Update state
            selected.request_count += 1
            if selected.rate_limit_rpm:
                # Calculate when this key will be rate limited
                requests_until_limit = selected.rate_limit_rpm - selected.request_count
                if requests_until_limit <= 0:
                    # This key will be rate limited
                    time_until_reset = 60 - (now - selected.last_reset_time)
                    selected.rate_limit_wait_until = now + time_until_reset

            return selected.key

    @property
    def base_url(self) -> str:
        return self.endpoint.base_url

    @property
    def model(self) -> str:
        """Get the model name, auto-detecting if needed."""
        if self._detected_model:
            return self._detected_model

        if self.endpoint.model:
            return self.endpoint.model

        if self.endpoint.auto_detect_model:
            # Auto-detect model from API
            from openai import OpenAI
            try:
                client = OpenAI(base_url=self.endpoint.base_url, api_key="EMPTY")
                models = client.models.list()
                if models.data:
                    self._detected_model = models.data[0].id
                    return self._detected_model
            except Exception:
                pass

        # Fallback to a default model name
        return "unknown"

    @property
    def name(self) -> str:
        return self.endpoint.name


@dataclass
class ApiCredentials:
    """Simple API credentials configuration (single key, no load balancing)."""

    base_url: str
    api_key: str
    model: str

    @classmethod
    def from_file(cls, path: Path) -> "ApiCredentials":
        """Load credentials from a JSON file.

        Args:
            path: Path to JSON file with base_url, api_key, and model

        Returns:
            ApiCredentials instance

        Raises:
            ValueError: If file is missing required fields
        """
        data = json.loads(path.read_text(encoding="utf-8"))
        base_url = data.get("base_url")
        api_key = data.get("api_key")
        model = data.get("model")

        if not all([base_url, api_key, model]):
            raise ValueError("API credentials file must contain base_url, api_key, and model")

        return cls(base_url=base_url, api_key=api_key, model=model)

    @classmethod
    def from_env(cls, model: str = "gpt-4o-mini") -> "ApiCredentials":
        """Load credentials from environment variables.

        Args:
            model: Model name to use (default: "gpt-4o-mini")

        Returns:
            ApiCredentials instance
        """
        from dotenv import load_dotenv

        try:
            load_dotenv()
        except Exception:
            pass

        base_url = os.getenv("OPENAI_BASE_URL")
        api_key = os.getenv("OPENAI_API_KEY", "EMPTY")

        return cls(base_url=base_url, api_key=api_key, model=model)


def load_endpoints(path: Path) -> Dict[str, ApiEndpoint]:
    """Load API endpoints from a JSON configuration file.

    File format:
    {
      "endpoints": [
        {
          "name": "Nvidia",
          "base_url": "https://api.example.com/v1",
          "model": "nvidia-model",
          "keys": [
            "key1",
            {"key": "key2", "weight": 2, "rate_limit_rpm": 40}
          ]
        },
        {
          "name": "Local",
          "base_url": "http://localhost:8000/v1",
          "auto_detect_model": true
        }
      ]
    }

    Args:
        path: Path to JSON file with endpoint configurations

    Returns:
        Dict mapping endpoint names to ApiEndpoint objects
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    endpoints_data = data.get("endpoints", [])

    endpoints = {}
    for endpoint_data in endpoints_data:
        if not isinstance(endpoint_data, dict):
            continue

        name = endpoint_data.get("name")
        base_url = endpoint_data.get("base_url")
        model = endpoint_data.get("model")
        auto_detect_model = endpoint_data.get("auto_detect_model", False)
        keys = endpoint_data.get("keys", [])

        if not all([name, base_url]):
            continue

        endpoints[name] = ApiEndpoint(
            name=name,
            base_url=base_url,
            model=model,
            auto_detect_model=auto_detect_model,
            keys=keys,
        )

    return endpoints


def load_endpoint(path: Path, name: str) -> LoadBalancingCredentials:
    """Load a specific endpoint by name from a configuration file.

    Args:
        path: Path to JSON file with endpoint configurations
        name: Name of the endpoint to load

    Returns:
        LoadBalancingCredentials instance

    Raises:
        ValueError: If endpoint not found
    """
    endpoints = load_endpoints(path)
    if name not in endpoints:
        raise ValueError(f"Endpoint '{name}' not found in configuration")

    return LoadBalancingCredentials(endpoints[name])


@dataclass
class Style:
    """A style template for generation."""

    name: str
    style: str


def load_styles(path: Path) -> List[Style]:
    """Load styles from a JSON file.

    Supports two formats:
    - List of strings: [{"name": "style_0", "style": "..."}, ...]
    - List of dicts: [{"name": "...", "style": "..."}, ...]

    Args:
        path: Path to JSON file with styles

    Returns:
        List of Style objects
    """
    raw_styles = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(raw_styles, list):
        raise ValueError("Styles file must contain a list")

    normalized: List[Style] = []
    for idx, item in enumerate(raw_styles):
        if isinstance(item, str):
            normalized.append(Style(name=f"style_{idx}", style=item))
        elif isinstance(item, dict) and "style" in item:
            name = str(item.get("name") or f"style_{idx}")
            normalized.append(Style(name=name, style=str(item["style"])))

    return normalized


def load_env() -> None:
    """Load .env file if present."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass
