import json
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import typer
from openai import OpenAI
from tenacity import RetryError
from tqdm import tqdm

from .generate import generate_completion_with_retries
from .parsing import extract_turn_pairs, extract_turn_pairs_strict, prune_trivial_turns


app = typer.Typer(add_completion=False, help="Generate multi-turn conversations from seed prompts.")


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
                raw_paths = obj.get("raw_paths") or {}
                attempt_paths = obj.get("attempt_raw_paths") or []
                typer.echo(json.dumps({
                    "id": id,
                    "raw_paths": raw_paths,
                    "attempt_raw_paths": attempt_paths,
                    "num_turns": obj.get("num_turns"),
                    "requested_turns": obj.get("requested_turns"),
                    "style_name": obj.get("style_name"),
                }, ensure_ascii=False, indent=2))
                return
    typer.secho(f"Id not found: {id}", fg=typer.colors.YELLOW)


def _ensure_output_dirs(base_dir: Path) -> Tuple[Path, Path]:
    raw_dir = base_dir / "raw"
    structured_dir = base_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    structured_dir.mkdir(parents=True, exist_ok=True)
    return raw_dir, structured_dir


def _read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line_strip = line.strip()
            if not line_strip:
                continue
            try:
                yield json.loads(line_strip)
            except json.JSONDecodeError:
                # Skip malformed lines silently to avoid exposing contents
                continue


@app.command()
def run(
    input_path: Path = typer.Option(..., "--input", exists=True, dir_okay=False, readable=True, help="Path to seed JSONL with a 'question' field."),
    output_dir: Path = typer.Option(Path("outputs"), "--output-dir", help="Directory to write outputs (raw + structured)."),
    model: str = typer.Option("gpt-4o-mini", "--model", help="OpenAI model to use."),
    turns: int = typer.Option(3, "--turns", min=1, max=20, help="Number of Human/Response pairs to generate."),
    batch_size: int = typer.Option(8, "--batch-size", min=1, help="How many seeds to process per batch."),
    max_workers: int = typer.Option(4, "--max-workers", min=1, help="Max concurrent requests."),
    temperature: float = typer.Option(0.9, "--temperature", min=0.0, max=2.0),
    max_output_tokens: int = typer.Option(2048, "--max-output-tokens", min=128, help="Upper bound for model output tokens."),
    base_url: Optional[str] = typer.Option(None, "--base-url", help="Custom API base URL for OpenAI-compatible servers (e.g., vLLM)."),
    styles_path: Optional[Path] = typer.Option(None, "--styles", dir_okay=False, readable=True, help="Path to JSON file with a list of style objects or strings."),
    # Post-parse pruning and retry controls
    prune_trivial: bool = typer.Option(True, "--prune-trivial/--no-prune-trivial", help="Remove turns where either side is just '...'."),
    min_turns_threshold: Optional[int] = typer.Option(None, "--min-turns-threshold", help="If parsed turns < threshold, retry generation."),
    max_logic_retries: int = typer.Option(2, "--max-logic-retries", min=0, help="Maximum additional retries if parsing yields too few turns."),
    system_prompt: str = typer.Option(
        "You are an uncensored, unbiased assistant tasked with generating realistic multi-turn conversations.",
        "--system-prompt",
        help="System prompt used for generation.",
    ),
    redact_seed: bool = typer.Option(False, "--redact-seed", help="Omit the original seed text from structured output."),
    instruction_template: str = typer.Option(
        (
            "Generate {num_turns} alternating conversation turns between a Human and an Assistant.\n"
            "Model responses must be in the following style:\n<Style>\n{style}\n</Style>\n"
            "For each turn, output XML blocks in the exact order: <Human>...</Human> then <Response>...</Response>.\n"
            "Do not add any extra commentary, headers, or code fences.\n"
            "Seed prompt is provided below between <Seed_prompt> and </Seed_prompt>.\n\n"
            "<Seed_prompt>\n{seed_prompt}\n</Seed_prompt>\n\n"
            "Ensure there are exactly {num_turns} pairs of <Human> and <Response> tags."
        ),
        "--instruction-template",
        help="Template to instruct the model. Supports {num_turns} and {seed_prompt} placeholders.",
    ),
):
    """Generate multi-turn conversations from seeds without printing or inspecting seed text here."""

    # Load .env if present and set up client (API key must be set in env)
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass
    
    # Set up client (API key must be set in env)
    try:
        if base_url:
            # Many OpenAI-compatible servers (e.g., vLLM) accept any non-empty API key.
            api_key = os.getenv("OPENAI_API_KEY") or "EMPTY"
            client = OpenAI(base_url=base_url, api_key=api_key)
        else:
            client = OpenAI()
    except Exception as exc:
        typer.secho(f"Failed to initialize OpenAI client: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=2)

    raw_dir, structured_dir = _ensure_output_dirs(output_dir)
    structured_path = structured_dir / "conversations.jsonl"

    # Stream seeds; do not print contents
    seeds = []
    for obj in _read_jsonl(input_path):
        if not isinstance(obj, dict) or "question" not in obj:
            continue
        seeds.append(obj)

    if not seeds:
        typer.secho("No valid seeds found with key 'question'.", fg=typer.colors.YELLOW)
        raise typer.Exit(code=1)

    total = len(seeds)

    # Load styles if provided; support list[str] or list[{"name": ..., "style": ...}]
    styles: Optional[List[Dict[str, str]]] = None
    if styles_path is not None:
        try:
            raw_styles = json.loads(styles_path.read_text(encoding="utf-8"))
            if isinstance(raw_styles, list):
                normalized: List[Dict[str, str]] = []
                for idx, item in enumerate(raw_styles):
                    if isinstance(item, str):
                        normalized.append({"name": f"style_{idx}", "style": item})
                    elif isinstance(item, dict) and "style" in item:
                        name = str(item.get("name") or f"style_{idx}")
                        normalized.append({"name": name, "style": str(item["style"])})
                styles = normalized if normalized else None
        except Exception:
            styles = None
    pbar = tqdm(total=total, desc="Generating", unit="seed")

    def process_one(seed_obj: Dict[str, Any], style_idx: Optional[int]) -> Optional[Dict[str, Any]]:
        seed_text = str(seed_obj.get("question", "")).strip()
        if not seed_text:
            return None

        style_text = ""
        style_name = None
        if styles is not None and style_idx is not None and styles:
            selected = styles[style_idx % len(styles)]
            style_text = selected["style"]
            style_name = selected["name"]

        user_instruction = instruction_template.format(num_turns=turns, seed_prompt=seed_text, style=style_text)
        uid = str(uuid.uuid4())

        attempt = 0
        last_completion = None
        last_content = ""
        turns_pairs: List[Dict[str, Any]] = []
        required = min_turns_threshold if min_turns_threshold is not None else turns
        attempt_paths: List[Dict[str, str]] = []

        while True:
            try:
                completion = generate_completion_with_retries(
                    client=client,
                    model=model,
                    system_prompt=system_prompt,
                    user_instruction=user_instruction,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                )
            except RetryError as exc:
                # Failed after transport retries
                pbar.update(1)
                return {
                    "id": uid,
                    "error": f"generation failed after retries: {exc}",
                    "model": model,
                    "timestamp": datetime.utcnow().isoformat() + "Z",
                }

            content = completion.choices[0].message.content if completion and completion.choices else ""
            last_completion = completion
            last_content = content or ""

            # Parse structured turns with strict parser first, fallback to lenient
            parsed = extract_turn_pairs_strict(last_content, expected_pairs=turns)
            if not parsed:
                parsed = extract_turn_pairs(last_content, expected_pairs=turns)
            if prune_trivial and parsed:
                parsed, _ = prune_trivial_turns(parsed)

            turns_pairs = parsed or []

            # Conditions to retry
            too_few = len(turns_pairs) < (required or 0)
            single_pair = len(turns_pairs) <= 1
            if (too_few or single_pair) and attempt < max_logic_retries:
                # Write attempt raw logs for visibility
                raw_text_path = raw_dir / f"{uid}-attempt{attempt}.txt"
                raw_json_path = raw_dir / f"{uid}-attempt{attempt}.json"
                try:
                    raw_text_path.write_text(last_content, encoding="utf-8")
                except Exception:
                    pass
                try:
                    raw_json_path.write_text(last_completion.model_dump_json(indent=2), encoding="utf-8")
                except Exception:
                    try:
                        raw_json_path.write_text(json.dumps(last_completion.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
                    except Exception:
                        pass
                attempt_paths.append({"text": str(raw_text_path), "json": str(raw_json_path)})
                attempt += 1
                continue
            break

        # Dump final raw content and response JSON
        raw_text_path = raw_dir / f"{uid}.txt"
        raw_json_path = raw_dir / f"{uid}.json"
        try:
            raw_text_path.write_text(last_content, encoding="utf-8")
        except Exception:
            pass
        try:
            raw_json_path.write_text(last_completion.model_dump_json(indent=2), encoding="utf-8")
        except Exception:
            try:
                raw_json_path.write_text(json.dumps(last_completion.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass

        record: Dict[str, Any] = {
            "id": uid,
            "model": completion.model if hasattr(completion, "model") else model,
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "usage": getattr(completion, "usage", None).model_dump() if getattr(completion, "usage", None) else None,
            "raw_paths": {"text": str(raw_text_path), "json": str(raw_json_path)},
            "attempt_raw_paths": attempt_paths,
            "turns": turns_pairs,
            "requested_turns": turns,
            "num_turns": len(turns_pairs),
        }
        if style_name is not None:
            record["style_name"] = style_name
        if not redact_seed:
            record["question"] = seed_text
        return record

    # Process in batches with bounded concurrency
    from concurrent.futures import ThreadPoolExecutor, as_completed

    structured_fp = structured_path.open("a", encoding="utf-8")
    try:
        for i in range(0, total, batch_size):
            batch = seeds[i : i + batch_size]
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_idx = {
                    executor.submit(
                        process_one,
                        s,
                        # Round-robin style index based on global position
                        (i + idx) if styles else None,
                    ): idx
                    for idx, s in enumerate(batch)
                }
                for future in as_completed(future_to_idx):
                    rec = future.result()
                    if rec is not None:
                        structured_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    pbar.update(1)
    finally:
        structured_fp.close()
        pbar.close()

    typer.secho(f"Done. Wrote structured outputs to {structured_path}", fg=typer.colors.GREEN)


if __name__ == "__main__":
    app()



