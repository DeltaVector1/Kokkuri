"""CLI for generating encyclopedia entries from transcripts."""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import typer
from tqdm import tqdm

from kokkuri.core import (
    ApiCredentials,
    GenerationContext,
    RawOutput,
    RawOutputManager,
    create_client,
    ensure_output_dirs,
    read_jsonl,
    write_jsonl,
)
from kokkuri.extensions.encyclopedia.parsing import extract_entry


ENCYCLOPEDIA_ENTRY_PROMPT_TEMPLATE = """<Overview>
You've been given a transcript of a YouTube video discussing {game_name}. Your task is to generate a Wikipedia-style encyclopedia entry for a specific topic based on:

1. Information from the transcript
2. Your own knowledge of the game/series

The entry should be written in an encyclopedic, third-person perspective as if documenting established lore.

<entry-topic>
{topic_name}
</entry-topic>

</Overview>

<Transcript>
{transcript}
</Transcript>

<Instructions>
1. First, write a <Rationale> section (5-6 sentences) that addresses:
   - What key information about this topic appears in the transcript
   - What additional context from your knowledge is relevant
   - What organizational structure will work best (chronological, thematic, etc.)
   - What tone and level of detail is appropriate
   - How to balance transcript content with broader lore context

2. Then, write the final encyclopedia entry within <entry></entry> tags following these style guidelines:
   - Write in third-person, objective encyclopedia style
   - Use plain text only (no bold, italics, em dashes, or markdown formatting)
   - Structure with clear paragraphs for different aspects (background, role, significance, etc.)
   - Prioritize information from the transcript but supplement with relevant lore
   - Write in present tense for current facts, past tense for historical events
   - Maintain a neutral, informative tone without speculation or editorial comments
</Instructions>"""


app = typer.Typer(add_completion=False, help="Generate encyclopedia entries from transcripts and tags.")


@app.command()
def run(
    transcripts_path: Path = typer.Option(..., "--transcripts", exists=True, dir_okay=False, readable=True),
    tags_path: Path = typer.Option(..., "--tags", exists=True, dir_okay=False, readable=True),
    output_dir: Path = typer.Option(Path("outputs"), "--output-dir"),
    api_creds: Path = typer.Option(..., "--api-creds", exists=True, dir_okay=False, readable=True),
    temperature: float = typer.Option(0.8, "--temperature", min=0.0, max=2.0),
    top_p: float = typer.Option(0.9, "--top-p", min=0.0, max=1.0),
    max_output_tokens: int = typer.Option(8192, "--max-output-tokens", min=128),
):
    """Generate encyclopedia entries for topics from transcripts."""
    creds = ApiCredentials.from_file(api_creds)
    client = create_client(base_url=creds.base_url, api_key=creds.api_key)

    raw_dir, structured_dir = ensure_output_dirs(output_dir)
    structured_path = structured_dir / "encyclopedia_entries.jsonl"

    transcripts_by_game = {}
    for obj in read_jsonl(transcripts_path):
        if isinstance(obj, dict) and "text" in obj and "game" in obj:
            game = obj["game"]
            transcripts_by_game[game] = obj["text"]

    if not transcripts_by_game:
        typer.secho("No valid transcripts found with 'text' and 'game' fields.", fg=typer.colors.YELLOW)
        raise typer.Exit(code=1)

    entries_to_generate: List[Tuple[str, str]] = []
    for obj in read_jsonl(tags_path):
        if isinstance(obj, dict) and "game" in obj and "text" in obj:
            game = obj["game"]
            tags_text = obj["text"]

            if game not in transcripts_by_game:
                continue

            tags = [tag.strip() for tag in tags_text.split('\n') if tag.strip()]
            for tag in tags:
                entries_to_generate.append((game, tag))

    if not entries_to_generate:
        typer.secho("No valid tags found to generate entries for.", fg=typer.colors.YELLOW)
        raise typer.Exit(code=1)

    total = len(entries_to_generate)
    typer.secho(f"Processing {total} encyclopedia entries across {len(transcripts_by_game)} games...", fg=typer.colors.BLUE)

    raw_manager = RawOutputManager(raw_dir)
    ctx = GenerationContext(
        model=creds.model,
        client=client,
        system_prompt="",
        temperature=temperature,
        max_tokens=max_output_tokens,
        top_p=top_p,
    )

    def process_one(game: str, topic: str) -> Dict[str, Any]:
        transcript_text = transcripts_by_game.get(game, "")

        if not transcript_text or not topic:
            return None

        import uuid
        uid = str(uuid.uuid4())

        instruction = ENCYCLOPEDIA_ENTRY_PROMPT_TEMPLATE.format(
            game_name=game,
            topic_name=topic,
            transcript=transcript_text
        )
        result = ctx.generate(instruction)

        if result.error:
            return {
                "id": uid,
                "game": game,
                "topic": topic,
                "error": result.error,
                "model": creds.model,
                "timestamp": result.timestamp,
            }

        raw_paths = raw_manager.write(RawOutput(
            id=uid,
            text_content=result.content,
            json_data=result.completion,
        ))

        entry_text = extract_entry(result.content)

        return {
            "id": uid,
            "game": game,
            "topic": topic,
            "text": entry_text if entry_text else "",
            "model": creds.model,
            "timestamp": result.timestamp,
            "usage": getattr(result.completion, "usage", None).model_dump() if getattr(result.completion, "usage", None) else None,
            "raw_paths": {"text": str(raw_paths.text), "json": str(raw_paths.json)},
        }

    records = []
    for game, topic in tqdm(entries_to_generate, desc="Generating entries", unit="entry"):
        rec = process_one(game, topic)
        if rec is not None:
            records.append(rec)

    write_jsonl(structured_path, records)
    typer.secho(f"Done. Wrote structured outputs to {structured_path}", fg=typer.colors.GREEN)


if __name__ == "__main__":
    app()
