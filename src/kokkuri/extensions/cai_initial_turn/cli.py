"""CLI for extracting and generating first turns from ShareGPT datasets."""

import json
import uuid
from datetime import datetime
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
    read_jsonl,
    write_jsonl,
)

try:
    from datasets import load_dataset
    HF_AVAILABLE = True
except Exception:
    HF_AVAILABLE = False


app = typer.Typer(add_completion=False, help="Generate responses to first human turns from ShareGPT datasets.")


def extract_first_human_turn(conversations: List[Dict[str, Any]]) -> Optional[str]:
    """Extract the first human turn from a ShareGPT-style conversation.

    Args:
        conversations: List of message dicts with 'from' and 'value' fields

    Returns:
        First human message content, or None if not found
    """
    for msg in conversations:
        role = msg.get("from", "")
        if role.lower() == "human":
            value = msg.get("value")
            if value and isinstance(value, str) and value.strip():
                return value.strip()
    return None


def load_from_huggingface(
    dataset_name: str,
    split: str = "train",
    limit: Optional[int] = None,
    conversation_key: str = "conversations",
) -> Iterable[Dict[str, Any]]:
    """Load dataset from HuggingFace and extract first human turns.

    Args:
        dataset_name: HuggingFace dataset name
        split: Dataset split to load
        limit: Maximum number of examples to process
        conversation_key: Key name containing the conversations list

    Yields:
        Dicts with 'prompt' field containing the first human turn
    """
    if not HF_AVAILABLE:
        typer.secho("HuggingFace datasets library not available. Install with: pip install datasets", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    typer.secho(f"Loading dataset {dataset_name}...", fg=typer.colors.BLUE)
    try:
        ds = load_dataset(dataset_name, split=split)
        if limit:
            ds = ds.select(range(min(limit, len(ds))))
    except Exception as exc:
        typer.secho(f"Failed to load dataset: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    total = len(ds)
    extracted = 0
    skipped = 0

    for row in ds:
        conversations = row.get(conversation_key) if isinstance(row, dict) else None

        if not conversations:
            skipped += 1
            continue

        first_human = extract_first_human_turn(conversations)
        if first_human:
            extracted += 1
            yield {"prompt": first_human}
        else:
            skipped += 1

    typer.secho(f"Loaded {total} rows, extracted {extracted} prompts, skipped {skipped}", fg=typer.colors.GREEN)


def load_from_local(input_path: Path, conversation_key: str = "conversations") -> Iterable[Dict[str, Any]]:
    """Load dataset from local JSONL file and extract first human turns.

    Args:
        input_path: Path to local JSONL file
        conversation_key: Key name containing the conversations list

    Yields:
        Dicts with 'prompt' field containing the first human turn
    """
    extracted = 0
    skipped = 0

    for obj in read_jsonl(input_path):
        if not isinstance(obj, dict):
            skipped += 1
            continue

        conversations = obj.get(conversation_key)
        if not conversations:
            skipped += 1
            continue

        # Handle if conversations is a JSON string
        if isinstance(conversations, str):
            try:
                conversations = json.loads(conversations)
            except Exception:
                skipped += 1
                continue

        if not isinstance(conversations, list):
            skipped += 1
            continue

        first_human = extract_first_human_turn(conversations)
        if first_human:
            extracted += 1
            yield {"prompt": first_human}
        else:
            skipped += 1

    typer.secho(f"Extracted {extracted} prompts, skipped {skipped}", fg=typer.colors.GREEN)


@app.command()
def run(
    output_dir: Path = typer.Option(Path("outputs"), "--output-dir", help="Directory to write outputs."),
    base_url: str = typer.Option("http://localhost:8001/v1", "--base-url", help="API base URL."),
    batch_size: int = typer.Option(8, "--batch-size", min=1, help="Prompts per batch."),
    max_workers: int = typer.Option(4, "--max-workers", min=1, help="Max concurrent requests."),
    temperature: float = typer.Option(0.9, "--temperature", min=0.0, max=2.0),
    max_output_tokens: int = typer.Option(2048, "--max-output-tokens", min=128),
    system_prompt: str = typer.Option("", "--system-prompt", help="System prompt to use."),
    # HuggingFace source
    dataset: Optional[str] = typer.Option(None, "--dataset", help="HuggingFace dataset name."),
    hf_split: str = typer.Option("train", "--split", help="Dataset split."),
    hf_limit: Optional[int] = typer.Option(None, "--limit", help="Max examples from HF dataset."),
    # Local source
    input: Optional[Path] = typer.Option(None, "--input", help="Local JSONL file path."),
    conversation_key: str = typer.Option("conversations", "--conversation-key", help="Key containing conversations."),
):
    """Generate responses to first human turns from ShareGPT datasets."""
    if not dataset and not input:
        typer.secho("Must specify either --dataset or --input", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    raw_dir, structured_dir = ensure_output_dirs(output_dir)
    structured_path = structured_dir / "cai_initial_turns.jsonl"

    # Load prompts
    if dataset:
        prompts = list(load_from_huggingface(dataset, split=hf_split, limit=hf_limit, conversation_key=conversation_key))
    else:
        prompts = list(load_from_local(input, conversation_key=conversation_key))

    if not prompts:
        typer.secho("No prompts found", fg=typer.colors.YELLOW)
        raise typer.Exit(code=1)

    typer.secho(f"Processing {len(prompts)} prompts...", fg=typer.colors.BLUE)

    # Set up API credentials (no keys, auto-detect model)
    endpoint = ApiEndpoint(
        name="CAI",
        base_url=base_url,
        auto_detect_model=True,
    )
    creds = LoadBalancingCredentials(endpoint)
    raw_manager = RawOutputManager(raw_dir)

    ctx = LoadBalancingGenerationContext(
        creds=creds,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_output_tokens,
    )

    def process_one(prompt_obj: Dict[str, Any]) -> Dict[str, Any]:
        prompt_text = prompt_obj.get("prompt", "").strip()
        if not prompt_text:
            return None

        uid = str(uuid.uuid4())

        result = ctx.generate(prompt_text)

        if result.error:
            return {
                "id": uid,
                "prompt": prompt_text,
                "error": result.error,
                "model": creds.model,
                "timestamp": result.timestamp,
            }

        raw_paths = raw_manager.write(RawOutput(
            id=uid,
            text_content=result.content,
            json_data=result.completion,
        ))

        return {
            "id": uid,
            "prompt": prompt_text,
            "response": result.content,
            "model": creds.model,
            "timestamp": result.timestamp,
            "usage": getattr(result.completion, "usage", None).model_dump() if getattr(result.completion, "usage", None) else None,
            "raw_paths": {"text": str(raw_paths.text), "json": str(raw_paths.json)},
        }

    # Process in batches
    records = []
    from kokkuri.core import process_items_parallel

    for batch_result in process_items_parallel(
        prompts,
        process_one,
        batch_size=batch_size,
        max_workers=max_workers,
        desc="Generating",
    ):
        if batch_result is not None:
            records.append(batch_result)

    write_jsonl(structured_path, records)
    typer.secho(f"Done. Wrote {len(records)} records to {structured_path}", fg=typer.colors.GREEN)


if __name__ == "__main__":
    app()
