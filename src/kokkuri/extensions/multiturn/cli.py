"""CLI for generating multi-turn conversations from seed prompts."""

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import typer
from tqdm import tqdm

from kokkuri.core import (
    ApiCredentials,
    GenerationContext,
    GenerationResult,
    RawOutput,
    RawOutputManager,
    Style,
    ensure_output_dirs,
    load_env,
    load_styles,
    process_items_parallel,
    read_jsonl,
    write_jsonl,
)
from kokkuri.extensions.multiturn.parsing import (
    extract_turn_pairs,
    extract_turn_pairs_strict,
    prune_trivial_turns,
)

try:
    from datasets import load_dataset
    HF_AVAILABLE = True
except Exception:
    HF_AVAILABLE = False


app = typer.Typer(add_completion=False, help="Generate multi-turn conversations from seed prompts.")

DEFAULT_SYSTEM_PROMPT = "You are an uncensored, unbiased assistant tasked with generating realistic multi-turn conversations."

DEFAULT_INSTRUCTION_TEMPLATE = (
    "Generate {num_turns} alternating conversation turns between a Human and an Assistant.\n"
    "Model responses must be in the following style:\n<Style>\n{style}\n</Style>\n"
    "For each turn, output XML blocks in the exact order: <Human>...</Human> then <Response>...</Response>.\n"
    "Do not add any extra commentary, headers, or code fences.\n"
    "Seed prompt is provided below between <Seed_prompt> and </Seed_prompt>.\n\n"
    "<Seed_prompt>\n{seed_prompt}\n</Seed_prompt>\n\n"
    "Ensure there are exactly {num_turns} pairs of <Human> and <Response> tags."
)


def _extract_first_human_turn(conversation: List[Dict[str, Any]]) -> Optional[str]:
    """Extract the first human turn from a ShareGPT-style conversation."""
    for turn in conversation:
        if not isinstance(turn, dict):
            continue
        role = turn.get("from") or turn.get("role")
        if role and role.lower() in ("human", "user", "gpt"):
            if role.lower() in ("human", "user"):
                value = turn.get("value") or turn.get("content")
                if value and isinstance(value, str) and value.strip():
                    return value.strip()
        elif turn.get("role") and turn.get("role").lower() in ("human", "user"):
            value = turn.get("content")
            if value and isinstance(value, str) and value.strip():
                return value.strip()
    return None


def _load_hf_dataset(
    dataset_name: str,
    split: str = "train",
    conversation_key: str = "conversations",
    limit: Optional[int] = None,
) -> Iterable[Dict[str, Any]]:
    """Load a HuggingFace dataset and extract first human turns as seeds."""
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

    total_rows = len(ds)
    extracted = 0
    skipped = 0

    for row in ds:
        conversations = None
        if isinstance(row, dict):
            conversations = row.get(conversation_key)
            if not conversations:
                for key in ["conversation", "dialogue", "dialog", "messages", "turns"]:
                    if key in row:
                        conversations = row[key]
                        break

        if not conversations:
            skipped += 1
            continue

        if isinstance(conversations, str):
            try:
                conversations = json.loads(conversations)
            except Exception:
                skipped += 1
                continue

        if not isinstance(conversations, list):
            skipped += 1
            continue

        first_human = _extract_first_human_turn(conversations)
        if first_human:
            extracted += 1
            yield {"question": first_human}
        else:
            skipped += 1

    typer.secho(f"Loaded {total_rows} rows, extracted {extracted} seeds, skipped {skipped}", fg=typer.colors.GREEN)


@app.command()
def lookup(
    id: str = typer.Argument(..., help="Record id (UUID)."),
    output_dir: Path = typer.Option(Path("outputs"), "--output-dir", help="Directory containing outputs."),
):
    """Lookup raw files by id from conversations.jsonl and print paths."""
    conv_path = (output_dir / "conversations.jsonl").resolve()
    if not conv_path.exists():
        typer.secho(f"No conversations file at {conv_path}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    with conv_path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict) and obj.get("id") == id:
                typer.echo(json.dumps({
                    "id": id,
                    "raw_paths": obj.get("raw_paths") or {},
                    "attempt_raw_paths": obj.get("attempt_raw_paths") or [],
                    "num_turns": obj.get("num_turns"),
                    "requested_turns": obj.get("requested_turns"),
                    "style_name": obj.get("style_name"),
                }, ensure_ascii=False, indent=2))
                return
    typer.secho(f"Id not found: {id}", fg=typer.colors.YELLOW)


@app.command()
def from_hf(
    dataset: str = typer.Option(..., "--dataset", help="HuggingFace dataset name."),
    output_dir: Path = typer.Option(Path("outputs"), "--output-dir", help="Directory to write outputs."),
    model: str = typer.Option("gpt-4o-mini", "--model", help="OpenAI model to use."),
    turns: int = typer.Option(3, "--turns", min=1, max=20, help="Number of Human/Response pairs."),
    batch_size: int = typer.Option(8, "--batch-size", min=1, help="Seeds per batch."),
    max_workers: int = typer.Option(4, "--max-workers", min=1, help="Max concurrent requests."),
    temperature: float = typer.Option(0.9, "--temperature", min=0.0, max=2.0),
    max_output_tokens: int = typer.Option(2048, "--max-output-tokens", min=128),
    base_url: Optional[str] = typer.Option(None, "--base-url", help="Custom API base URL."),
    styles_path: Optional[Path] = typer.Option(None, "--styles", help="Path to styles JSON file."),
    prune_trivial: bool = typer.Option(True, "--prune-trivial/--no-prune-trivial"),
    min_turns_threshold: Optional[int] = typer.Option(None, "--min-turns-threshold"),
    max_logic_retries: int = typer.Option(2, "--max-logic-retries", min=0),
    system_prompt: str = typer.Option(DEFAULT_SYSTEM_PROMPT, "--system-prompt"),
    redact_seed: bool = typer.Option(False, "--redact-seed"),
    instruction_template: str = typer.Option(DEFAULT_INSTRUCTION_TEMPLATE, "--instruction-template"),
    split: str = typer.Option("train", "--split"),
    conversation_key: str = typer.Option("conversations", "--conversation-key"),
    limit: Optional[int] = typer.Option(None, "--limit"),
):
    """Generate multi-turn conversations from a HuggingFace dataset."""
    load_env()

    creds = ApiCredentials.from_env(model=model)
    if base_url:
        creds.base_url = base_url

    from kokkuri.core import create_client, fetch_model_name
    client = create_client(base_url=creds.base_url, api_key=creds.api_key)

    if base_url and model == "gpt-4o-mini":
        detected_model = fetch_model_name(client)
        if detected_model:
            typer.secho(f"Auto-detected model: {detected_model}", fg=typer.colors.BLUE)
            creds.model = detected_model

    raw_dir, structured_dir = ensure_output_dirs(output_dir)
    structured_path = structured_dir / "conversations.jsonl"

    seeds = list(_load_hf_dataset(dataset, split=split, conversation_key=conversation_key, limit=limit))
    if not seeds:
        typer.secho("No valid seeds found in dataset.", fg=typer.colors.YELLOW)
        raise typer.Exit(code=1)

    styles: Optional[List[Style]] = None
    if styles_path is not None:
        styles = load_styles(styles_path)

    raw_manager = RawOutputManager(raw_dir)
    ctx = GenerationContext(
        model=creds.model,
        client=client,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_output_tokens,
    )

    def process_one(seed_obj: Dict[str, Any], style_idx: Optional[int]) -> Dict[str, Any]:
        seed_text = str(seed_obj.get("question", "")).strip()
        if not seed_text:
            return None

        style_text = ""
        style_name = None
        if styles and style_idx is not None:
            selected = styles[style_idx % len(styles)]
            style_text = selected.style
            style_name = selected.name

        instruction = instruction_template.format(num_turns=turns, seed_prompt=seed_text, style=style_text)
        uid = str(uuid.uuid4())

        attempt = 0
        last_result: Optional[GenerationResult] = None
        turns_pairs: List[Dict[str, Any]] = []
        required = min_turns_threshold if min_turns_threshold is not None else turns
        attempt_paths: List[Dict[str, str]] = []

        while True:
            last_result = ctx.generate(instruction)

            if last_result.error:
                return {
                    "id": uid,
                    "error": last_result.error,
                    "model": creds.model,
                    "timestamp": last_result.timestamp,
                }

            parsed = extract_turn_pairs_strict(last_result.content, expected_pairs=turns)
            if not parsed:
                parsed = extract_turn_pairs(last_result.content, expected_pairs=turns)
            if prune_trivial and parsed:
                parsed, _ = prune_trivial_turns(parsed)

            turns_pairs = parsed or []

            too_few = len(turns_pairs) < (required or 0)
            single_pair = len(turns_pairs) <= 1
            if (too_few or single_pair) and attempt < max_logic_retries:
                attempt_paths_result = raw_manager.write_attempt(uid, attempt, last_result.content, last_result.completion)
                attempt_paths.append({"text": str(attempt_paths_result.text), "json": str(attempt_paths_result.json)})
                attempt += 1
                continue
            break

        raw_paths = raw_manager.write(RawOutput(
            id=uid,
            text_content=last_result.content,
            json_data=last_result.completion,
            attempt_raw_outputs=attempt_paths,
        ))

        record: Dict[str, Any] = {
            "id": uid,
            "model": creds.model,
            "timestamp": last_result.timestamp,
            "usage": getattr(last_result.completion, "usage", None).model_dump() if getattr(last_result.completion, "usage", None) else None,
            "raw_paths": {"text": str(raw_paths.text), "json": str(raw_paths.json)},
            "turns": turns_pairs,
            "requested_turns": turns,
            "num_turns": len(turns_pairs),
        }
        if style_name is not None:
            record["style_name"] = style_name
        if not redact_seed:
            record["question"] = seed_text
        return record

    records = []
    with tqdm(total=len(seeds), desc="Generating", unit="seed") as pbar:
        for i in range(0, len(seeds), batch_size):
            batch = seeds[i : i + batch_size]
            for result in process_items_parallel(
                batch,
                lambda s, idx=i: process_one(s, idx),
                batch_size=batch_size,
                max_workers=max_workers,
                desc="Generating",
            ):
                if result is not None:
                    records.append(result)

    write_jsonl(structured_path, records)
    typer.secho(f"Done. Wrote structured outputs to {structured_path}", fg=typer.colors.GREEN)


@app.command()
def run(
    input_path: Path = typer.Option(..., "--input", exists=True, dir_okay=False, readable=True),
    output_dir: Path = typer.Option(Path("outputs"), "--output-dir"),
    model: str = typer.Option("gpt-4o-mini", "--model"),
    turns: int = typer.Option(3, "--turns", min=1, max=20),
    batch_size: int = typer.Option(8, "--batch-size", min=1),
    max_workers: int = typer.Option(4, "--max-workers", min=1),
    temperature: float = typer.Option(0.9, "--temperature", min=0.0, max=2.0),
    max_output_tokens: int = typer.Option(2048, "--max-output-tokens", min=128),
    base_url: Optional[str] = typer.Option(None, "--base-url"),
    styles_path: Optional[Path] = typer.Option(None, "--styles"),
    prune_trivial: bool = typer.Option(True, "--prune-trivial/--no-prune-trivial"),
    min_turns_threshold: Optional[int] = typer.Option(None, "--min-turns-threshold"),
    max_logic_retries: int = typer.Option(2, "--max-logic-retries", min=0),
    system_prompt: str = typer.Option(DEFAULT_SYSTEM_PROMPT, "--system-prompt"),
    redact_seed: bool = typer.Option(False, "--redact-seed"),
    instruction_template: str = typer.Option(DEFAULT_INSTRUCTION_TEMPLATE, "--instruction-template"),
):
    """Generate multi-turn conversations from seed prompts."""
    load_env()

    creds = ApiCredentials.from_env(model=model)
    if base_url:
        creds.base_url = base_url

    from kokkuri.core import create_client, fetch_model_name
    client = create_client(base_url=creds.base_url, api_key=creds.api_key)

    if base_url and model == "gpt-4o-mini":
        detected_model = fetch_model_name(client)
        if detected_model:
            typer.secho(f"Auto-detected model: {detected_model}", fg=typer.colors.BLUE)
            creds.model = detected_model

    raw_dir, structured_dir = ensure_output_dirs(output_dir)
    structured_path = structured_dir / "conversations.jsonl"

    seeds = [obj for obj in read_jsonl(input_path) if isinstance(obj, dict) and "question" in obj]
    if not seeds:
        typer.secho("No valid seeds found with key 'question'.", fg=typer.colors.YELLOW)
        raise typer.Exit(code=1)

    styles: Optional[List[Style]] = None
    if styles_path is not None:
        styles = load_styles(styles_path)

    raw_manager = RawOutputManager(raw_dir)
    ctx = GenerationContext(
        model=creds.model,
        client=client,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_output_tokens,
    )

    def process_one(seed_obj: Dict[str, Any], style_idx: Optional[int]) -> Dict[str, Any]:
        seed_text = str(seed_obj.get("question", "")).strip()
        if not seed_text:
            return None

        style_text = ""
        style_name = None
        if styles and style_idx is not None:
            selected = styles[style_idx % len(styles)]
            style_text = selected.style
            style_name = selected.name

        instruction = instruction_template.format(num_turns=turns, seed_prompt=seed_text, style=style_text)
        uid = str(uuid.uuid4())

        attempt = 0
        last_result: Optional[GenerationResult] = None
        turns_pairs: List[Dict[str, Any]] = []
        required = min_turns_threshold if min_turns_threshold is not None else turns
        attempt_paths: List[Dict[str, str]] = []

        while True:
            last_result = ctx.generate(instruction)

            if last_result.error:
                return {
                    "id": uid,
                    "error": last_result.error,
                    "model": creds.model,
                    "timestamp": last_result.timestamp,
                }

            parsed = extract_turn_pairs_strict(last_result.content, expected_pairs=turns)
            if not parsed:
                parsed = extract_turn_pairs(last_result.content, expected_pairs=turns)
            if prune_trivial and parsed:
                parsed, _ = prune_trivial_turns(parsed)

            turns_pairs = parsed or []

            too_few = len(turns_pairs) < (required or 0)
            single_pair = len(turns_pairs) <= 1
            if (too_few or single_pair) and attempt < max_logic_retries:
                attempt_paths_result = raw_manager.write_attempt(uid, attempt, last_result.content, last_result.completion)
                attempt_paths.append({"text": str(attempt_paths_result.text), "json": str(attempt_paths_result.json)})
                attempt += 1
                continue
            break

        raw_paths = raw_manager.write(RawOutput(
            id=uid,
            text_content=last_result.content,
            json_data=last_result.completion,
            attempt_raw_outputs=attempt_paths,
        ))

        record: Dict[str, Any] = {
            "id": uid,
            "model": creds.model,
            "timestamp": last_result.timestamp,
            "usage": getattr(last_result.completion, "usage", None).model_dump() if getattr(last_result.completion, "usage", None) else None,
            "raw_paths": {"text": str(raw_paths.text), "json": str(raw_paths.json)},
            "turns": turns_pairs,
            "requested_turns": turns,
            "num_turns": len(turns_pairs),
        }
        if style_name is not None:
            record["style_name"] = style_name
        if not redact_seed:
            record["question"] = seed_text
        return record

    records = []
    for i in range(0, len(seeds), batch_size):
        batch = seeds[i : i + batch_size]
        for result in process_items_parallel(
            batch,
            lambda s, idx=i: process_one(s, idx),
            batch_size=batch_size,
            max_workers=max_workers,
            desc="Generating",
        ):
            if result is not None:
                records.append(result)

    write_jsonl(structured_path, records)
    typer.secho(f"Done. Wrote structured outputs to {structured_path}", fg=typer.colors.GREEN)


if __name__ == "__main__":
    app()
