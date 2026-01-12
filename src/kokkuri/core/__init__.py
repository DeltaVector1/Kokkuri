"""Core library for API data generation."""

from kokkuri.core.api import (
    GenerationContext,
    GenerationResult,
    LoadBalancingGenerationContext,
    create_client,
    fetch_model_name,
    process_items_parallel,
    process_items_sequential,
)
from kokkuri.core.config import (
    ApiCredentials,
    ApiEndpoint,
    ApiKeyConfig,
    LoadBalancingCredentials,
    Style,
    load_endpoint,
    load_endpoints,
    load_env,
    load_styles,
)
from kokkuri.core.io import (
    RawOutput,
    RawOutputManager,
    RawOutputPaths,
    completion_to_json_dict,
    ensure_output_dirs,
    read_jsonl,
    write_jsonl,
)

__all__ = [
    # API
    "GenerationContext",
    "GenerationResult",
    "LoadBalancingGenerationContext",
    "create_client",
    "fetch_model_name",
    "process_items_parallel",
    "process_items_sequential",
    # Config
    "ApiCredentials",
    "ApiEndpoint",
    "ApiKeyConfig",
    "LoadBalancingCredentials",
    "Style",
    "load_endpoint",
    "load_endpoints",
    "load_env",
    "load_styles",
    # IO
    "RawOutput",
    "RawOutputManager",
    "RawOutputPaths",
    "completion_to_json_dict",
    "ensure_output_dirs",
    "read_jsonl",
    "write_jsonl",
]
