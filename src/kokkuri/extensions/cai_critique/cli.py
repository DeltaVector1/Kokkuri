"""CLI for CAI critique and revision generation."""

import json
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import typer
from tqdm import tqdm

from kokkuri.core import (
    ApiEndpoint,
    LoadBalancingCredentials,
    LoadBalancingGenerationContext,
    RawOutput,
    RawOutputManager,
    ensure_output_dirs,
    load_endpoints,
    read_jsonl,
    write_jsonl,
)
from kokkuri.extensions.cai_critique.generate import (
    Alternatives,
    Principle,
    assign_principles_evenly,
    build_critique_conversation,
    build_revision_conversation,
    load_alternatives,
    load_principles,
)

app = typer.Typer(add_completion=False, help="Generate critiques and revisions using constitutional AI principles.")


def load_seeds(input_path: Path) -> Iterable[Dict[str, Any]]:
    """Load seed prompts from JSONL file.

    Args:
        input_path: Path to JSONL file with prompt/response fields

    Yields:
        Dicts with 'prompt' and 'response' fields
    """
    for obj in read_jsonl(input_path):
        if isinstance(obj, dict) and obj.get("prompt") and obj.get("response"):
            yield obj


def extract_revision_xml(response: str) -> str:
    """Extract content from <revision> XML tags.

    Args:
        response: Response that may contain <revision> tags

    Returns:
        Content within <revision> tags, or original response if no tags found
    """
    match = re.search(r'<revision>(.*?)</revision>', response, re.DOTALL)
    if match:
        return match.group(1).strip()
    return response


@app.command()
def run(
    input: Path = typer.Option(..., "--input", help="Input JSONL file with seed prompts."),
    output_dir: Path = typer.Option(Path("outputs"), "--output-dir", help="Directory to write outputs."),
    # Single endpoint mode
    base_url: str = typer.Option(
        "http://localhost:8001/v1",
        "--base-url",
        help="API base URL (single endpoint mode). Use --config for multi-endpoint."
    ),
    # Multi-endpoint mode
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        help="Path to api_config.json with multiple endpoints. Overrides --base-url.",
    ),
    endpoints: Optional[str] = typer.Option(
        None,
        "--endpoints",
        help="Comma-separated endpoint names to use (e.g., 'Nvidia,Local'). Requires --config.",
    ),
    # Generation options
    batch_size: int = typer.Option(8, "--batch-size", min=1, help="Prompts per batch per endpoint."),
    max_workers: int = typer.Option(4, "--max-workers", min=1, help="Max concurrent requests per endpoint."),
    temperature: float = typer.Option(0.7, "--temperature", min=0.0, max=2.0),
    max_output_tokens: int = typer.Option(2048, "--max-output-tokens", min=128),
    system_prompt: str = typer.Option(
        "You are a helpful assistant that carefully critiques and revises responses.",
        "--system-prompt",
        help="System prompt to use.",
    ),
    # Principle options
    principles_path: Optional[Path] = typer.Option(
        None,
        "--principles",
        help="Path to principles.json (default: /tank/mango/cai_trace_gen/prompts/principles.json)",
    ),
    alternatives_path: Optional[Path] = typer.Option(
        None,
        "--alternatives",
        help="Path to alternatives.json (default: /tank/mango/cai_trace_gen/prompts/alternatives.json)",
    ),
    shuffle_principles: bool = typer.Option(
        True,
        "--shuffle-principles/--no-shuffle-principles",
        help="Shuffle principles before each round of assignment.",
    ),
    limit: Optional[int] = typer.Option(
        None,
        "--limit",
        min=1,
        help="Limit number of seeds to process (for testing).",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        help="Enable verbose logging.",
    ),
):
    """Generate critiques and revisions using constitutional AI principles.

    Each seed prompt is assigned a principle (evenly distributed), then:
    1. Critique prompt is generated
    2. Revision prompt is generated
    3. Final output is a single-turn (prompt, revised_response) pair

    Multi-endpoint mode:
        Use --config and --endpoints to distribute workload across multiple API endpoints.
        Items are distributed round-robin across endpoints.
    """
    # Load principles and alternatives
    principles = load_principles(principles_path) if principles_path else load_principles()
    alternatives: Alternatives = load_alternatives(alternatives_path) if alternatives_path else load_alternatives()

    typer.secho(f"Loaded {len(principles)} principles", fg=typer.colors.BLUE)

    # Load seeds
    seeds = list(load_seeds(input))
    if not seeds:
        typer.secho("No seed prompts found", fg=typer.colors.YELLOW)
        raise typer.Exit(code=1)

    # Apply limit if specified
    if limit:
        original_count = len(seeds)
        seeds = seeds[:limit]
        typer.secho(f"Limited to {len(seeds)} seeds (from {original_count} total)", fg=typer.colors.YELLOW)

    typer.secho(f"Loaded {len(seeds)} seed prompts", fg=typer.colors.BLUE)

    # Assign principles evenly
    assigned_principles = assign_principles_evenly(len(seeds), principles, shuffle=shuffle_principles)

    # Verify even distribution
    principle_counts = {}
    for p in assigned_principles:
        principle_counts[p.name] = principle_counts.get(p.name, 0) + 1

    typer.secho(f"Principle distribution (min={min(principle_counts.values())}, max={max(principle_counts.values())})", fg=typer.colors.BLUE)

    # Set up output
    raw_dir, structured_dir = ensure_output_dirs(output_dir)
    structured_path = structured_dir / "cai_critique_revisions.jsonl"
    raw_manager = RawOutputManager(raw_dir)

    # Set up API endpoint(s)
    endpoint_contexts: List[tuple[str, LoadBalancingGenerationContext]] = []

    if config:
        # Multi-endpoint mode
        all_endpoints = load_endpoints(config)

        if endpoints:
            endpoint_names = [e.strip() for e in endpoints.split(",")]
        else:
            endpoint_names = list(all_endpoints.keys())

        for name in endpoint_names:
            if name not in all_endpoints:
                typer.secho(f"Endpoint '{name}' not found in config", fg=typer.colors.RED)
                raise typer.Exit(code=1)

            endpoint = all_endpoints[name]
            creds = LoadBalancingCredentials(endpoint)
            ctx = LoadBalancingGenerationContext(
                creds=creds,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_output_tokens,
            )
            endpoint_contexts.append((name, ctx))

        typer.secho(f"Using {len(endpoint_contexts)} endpoints: {', '.join(n for n, _ in endpoint_contexts)}", fg=typer.colors.BLUE)
        if verbose:
            for name, ctx in endpoint_contexts:
                typer.secho(f"  - {name}: {ctx.creds.base_url} (model: {ctx.creds.model})", fg=typer.colors.WHITE)
    else:
        # Single endpoint mode
        endpoint = ApiEndpoint(
            name="Default",
            base_url=base_url,
            auto_detect_model=True,
        )
        creds = LoadBalancingCredentials(endpoint)
        ctx = LoadBalancingGenerationContext(
            creds=creds,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_output_tokens,
        )
        endpoint_contexts.append(("Default", ctx))

    def process_one(item: tuple[Dict[str, Any], Principle], ctx: LoadBalancingGenerationContext) -> Dict[str, Any]:
        seed, principle = item
        seed_prompt = seed.get("prompt", "").strip()
        seed_response = seed.get("response", "").strip()

        if not seed_prompt or not seed_response:
            if verbose:
                typer.secho("Skipping empty seed", fg=typer.colors.WHITE)
            return None

        uid = str(uuid.uuid4())

        if verbose:
            typer.secho(f"[{uid[:8]}] Processing with principle: {principle.name}", fg=typer.colors.WHITE)

        # Step 1: Generate critique using conversation API
        critique_messages = build_critique_conversation(
            seed_prompt=seed_prompt,
            seed_response=seed_response,
            principle=principle,
            alternatives=alternatives,
        )

        # Store the actual user prompt that was sent
        critique_user_prompt = critique_messages[-1]["content"]

        if verbose:
            typer.secho(f"[{uid[:8]}] Generating critique...", fg=typer.colors.WHITE)

        critique_result = ctx.generate_conversation(critique_messages)

        if critique_result.error:
            if verbose:
                typer.secho(f"[{uid[:8]}] Critique failed: {critique_result.error}", fg=typer.colors.RED)
            return {
                "id": uid,
                "prompt": seed_prompt,
                "error": f"critique generation failed: {critique_result.error}",
                "model": ctx.creds.model,
                "timestamp": critique_result.timestamp,
                "endpoint": ctx.creds.name,
                "principle": principle.name,
            }

        critique_content = critique_result.content

        if verbose:
            typer.secho(f"[{uid[:8]}] Critique generated ({len(critique_content)} chars)", fg=typer.colors.WHITE)

        # Step 2: Generate revision using conversation API with full history
        revision_messages = build_revision_conversation(
            seed_prompt=seed_prompt,
            seed_response=seed_response,
            critique_prompt=critique_user_prompt,
            critique_response=critique_content,
            principle=principle,
            alternatives=alternatives,
        )

        if verbose:
            typer.secho(f"[{uid[:8]}] Generating revision...", fg=typer.colors.WHITE)

        revision_result = ctx.generate_conversation(revision_messages)

        if revision_result.error:
            if verbose:
                typer.secho(f"[{uid[:8]}] Revision failed: {revision_result.error}", fg=typer.colors.RED)
            return {
                "id": uid,
                "prompt": seed_prompt,
                "error": f"revision generation failed: {revision_result.error}",
                "model": ctx.creds.model,
                "timestamp": revision_result.timestamp,
                "endpoint": ctx.creds.name,
                "principle": principle.name,
            }

        # Extract content from <revision> tags if present
        revision_content = extract_revision_xml(revision_result.content)

        # Write raw outputs for both critique and revision
        critique_uid = f"{uid}_critique"
        revision_uid = f"{uid}_revision"

        critique_raw_paths = raw_manager.write(RawOutput(
            id=critique_uid,
            text_content=critique_result.content,
            json_data=critique_result.completion,
        ))

        revision_raw_paths = raw_manager.write(RawOutput(
            id=revision_uid,
            text_content=revision_result.content,
            json_data=revision_result.completion,
        ))

        # Also save the full conversation as a separate file
        conversation = {
            "seed": {
                "prompt": seed_prompt,
                "response": seed_response,
            },
            "principle": {
                "name": principle.name,
                "critique_template": principle.critique,
                "revision_template": principle.revision,
            },
            "critique_turn": {
                "messages_sent": critique_messages,
                "response": critique_result.content,
                "model": ctx.creds.model,
                "usage": getattr(critique_result.completion, "usage", None).model_dump() if getattr(critique_result.completion, "usage", None) else None,
            },
            "revision_turn": {
                "messages_sent": revision_messages,
                "response_raw": revision_result.content,
                "response_extracted": revision_content,
                "model": ctx.creds.model,
                "usage": getattr(revision_result.completion, "usage", None).model_dump() if getattr(revision_result.completion, "usage", None) else None,
            },
        }

        # Write conversation JSON
        conversation_path = raw_dir / f"{uid}_conversation.json"
        conversation_path.write_text(json.dumps(conversation, ensure_ascii=False, indent=2))

        if verbose:
            typer.secho(f"[{uid[:8]}] Complete: {len(revision_content)} chars from {ctx.creds.name}", fg=typer.colors.GREEN)

        return {
            "id": uid,
            "prompt": seed_prompt,
            "response": revision_content,
            "model": ctx.creds.model,
            "timestamp": revision_result.timestamp,
            "usage": getattr(revision_result.completion, "usage", None).model_dump() if getattr(revision_result.completion, "usage", None) else None,
            "raw_paths": {
                "critique": {"text": str(critique_raw_paths.text), "json": str(critique_raw_paths.json)},
                "revision": {"text": str(revision_raw_paths.text), "json": str(revision_raw_paths.json)},
                "conversation": str(conversation_path),
            },
            "endpoint": ctx.creds.name,
            "principle": principle.name,
            "critique_content": critique_content,
        }

    # Distribute items across endpoints
    items = list(zip(seeds, assigned_principles))
    records = []

    # Split items round-robin across endpoints
    endpoint_items: List[List[tuple[Dict[str, Any], Principle]]] = [[] for _ in endpoint_contexts]
    for i, item in enumerate(items):
        endpoint_items[i % len(endpoint_items)].append(item)

    # Process each endpoint's items in parallel
    with tqdm(total=len(items), desc="Generating", unit="item") as pbar:
        with ThreadPoolExecutor(max_workers=len(endpoint_contexts) * max_workers) as executor:
            futures = []
            for (endpoint_name, ctx), ep_items in zip(endpoint_contexts, endpoint_items):
                if not ep_items:
                    continue

                for batch_start in range(0, len(ep_items), batch_size):
                    batch = ep_items[batch_start:batch_start + batch_size]
                    for item in batch:
                        future = executor.submit(process_one, item, ctx)
                        futures.append((future, endpoint_name))

            for future, endpoint_name in futures:
                result = future.result()
                if result is not None:
                    records.append(result)
                pbar.update(1)

    write_jsonl(structured_path, records)
    typer.secho(f"Done. Wrote {len(records)} records to {structured_path}", fg=typer.colors.GREEN)

    # Show per-endpoint stats
    endpoint_stats = {}
    for r in records:
        ep = r.get("endpoint", "Unknown")
        endpoint_stats[ep] = endpoint_stats.get(ep, 0) + 1

    typer.secho("Endpoint distribution:", fg=typer.colors.BLUE)
    for ep, count in endpoint_stats.items():
        typer.secho(f"  {ep}: {count}", fg=typer.colors.BLUE)


if __name__ == "__main__":
    app()
