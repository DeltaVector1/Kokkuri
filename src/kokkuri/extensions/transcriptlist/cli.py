"""CLI for extracting tags from video transcripts."""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict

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
from kokkuri.extensions.transcriptlist.parsing import extract_tags


TRANSCRIPT_TAG_PROMPT_TEMPLATE = """<Overview>
You've been given a transcript of a YouTube video discussing an {game_name}. Your task is to extract and list all significant topics mentioned in the transcript. Topics include:
- Character names (pilots, AI entities, NPCs)
- Organizations and corporations (companies, factions, groups)
- Mech names and codenames (ACs, enemy units)
- Locations (facilities, regions, planets)
- Key events (battles, missions, plot points)
- Weapons and equipment (if prominently discussed)
- Game-specific terminology (if it represents a major concept)

Focus on proper nouns and specific entities that are central to the discussion, not generic terms.
</Overview>

<Transcript>
{transcript}
</Transcript>

<Instructions>
1. First, analyze the transcript within <Rationale></Rationale> tags:
   - Identify which entities appear multiple times or are discussed in detail
   - Note which topics are central to the video's narrative vs. mentioned in passing
   - Consider what a viewer might want to reference or search for later

2. Then, output your final list within <tags></tags> XML tags:
   - One topic per line
   - Use the exact names/terms as they appear in the transcript
   - Order by significance (most discussed/important first)
   - Include 5-20 tags depending on transcript length and content density
</Instructions>

<Output Format Example>
<Rationale>
The transcript focuses heavily on the protagonist Raven and their battles against Nineball. White Glint is mentioned multiple times as a legendary AC. Corporations like Anatolia and Interior Union are discussed as major factions...
</Rationale>

<tags>
Raven
Nineball
White Glint
Anatolia
Interior Union
</tags>
</Output Format Example>"""


app = typer.Typer(add_completion=False, help="Generate tag lists from video transcripts.")


@app.command()
def run(
    input_path: Path = typer.Option(..., "--input", exists=True, dir_okay=False, readable=True),
    output_dir: Path = typer.Option(Path("outputs"), "--output-dir"),
    api_creds: Path = typer.Option(..., "--api-creds", exists=True, dir_okay=False, readable=True),
    temperature: float = typer.Option(0.8, "--temperature", min=0.0, max=2.0),
    top_p: float = typer.Option(0.9, "--top-p", min=0.0, max=1.0),
    max_output_tokens: int = typer.Option(8192, "--max-output-tokens", min=128),
):
    """Generate tag lists from video transcripts."""
    creds = ApiCredentials.from_file(api_creds)
    client = create_client(base_url=creds.base_url, api_key=creds.api_key)

    raw_dir, structured_dir = ensure_output_dirs(output_dir)
    structured_path = structured_dir / "transcript_tags.jsonl"

    transcripts = [obj for obj in read_jsonl(input_path) if isinstance(obj, dict) and "text" in obj and "game" in obj]
    if not transcripts:
        typer.secho("No valid transcripts found with 'text' and 'game' fields.", fg=typer.colors.YELLOW)
        raise typer.Exit(code=1)

    total = len(transcripts)
    typer.secho(f"Processing {total} transcripts...", fg=typer.colors.BLUE)

    raw_manager = RawOutputManager(raw_dir)
    ctx = GenerationContext(
        model=creds.model,
        client=client,
        system_prompt="",
        temperature=temperature,
        max_tokens=max_output_tokens,
        top_p=top_p,
    )

    def process_one(transcript_obj: Dict[str, Any]) -> Dict[str, Any]:
        transcript_text = str(transcript_obj.get("text", "")).strip()
        game_name = str(transcript_obj.get("game", "")).strip()

        if not transcript_text or not game_name:
            return None

        import uuid
        uid = str(uuid.uuid4())

        instruction = TRANSCRIPT_TAG_PROMPT_TEMPLATE.format(game_name=game_name, transcript=transcript_text)
        result = ctx.generate(instruction)

        if result.error:
            return {
                "id": uid,
                "game": game_name,
                "error": result.error,
                "model": creds.model,
                "timestamp": result.timestamp,
            }

        raw_paths = raw_manager.write(RawOutput(
            id=uid,
            text_content=result.content,
            json_data=result.completion,
        ))

        tags_text = extract_tags(result.content)

        return {
            "id": uid,
            "game": game_name,
            "text": tags_text if tags_text else "",
            "model": creds.model,
            "timestamp": result.timestamp,
            "usage": getattr(result.completion, "usage", None).model_dump() if getattr(result.completion, "usage", None) else None,
            "raw_paths": {"text": str(raw_paths.text), "json": str(raw_paths.json)},
        }

    records = []
    for transcript_obj in tqdm(transcripts, desc="Generating tags", unit="transcript"):
        rec = process_one(transcript_obj)
        if rec is not None:
            records.append(rec)

    write_jsonl(structured_path, records)
    typer.secho(f"Done. Wrote structured outputs to {structured_path}", fg=typer.colors.GREEN)


if __name__ == "__main__":
    app()
