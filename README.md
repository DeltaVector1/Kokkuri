# Multi-turn Dataset Generator (UV + OpenAI)

Generates realistic multi-turn conversations from a JSONL of seed prompts using the OpenAI Chat Completions API. The tool batches requests, supports concurrency, parses XML-tagged turns, and writes both raw and structured logs.

Important: This CLI does not print or inspect seed contents in the console. It reads a `question` field per line from the input JSONL and instructs the model to produce exactly N `<Human></Human>` and `<Response></Response>` pairs per seed.

## Prerequisites

- Install `uv` (recommended): see `https://docs.astral.sh/uv/`.
- Python 3.10+
- Set `OPENAI_API_KEY` in your environment.

```bash
# macOS/Linux example
export OPENAI_API_KEY="sk-..."
```

## Setup with UV

```bash
cd /Users/austral/Documents/Coding/Refusals-V3
uv venv
source .venv/bin/activate
uv sync
```

## Input Format

`Seed-prompts.jsonl` should contain one JSON object per line with a `question` key. Example shape (do not paste real seeds here):

```json
{ "question": "<seed text>" }
```

## Usage

```bash
uv run generate-multiturn \
  --input /Users/austral/Documents/Coding/Refusals-V3/Seed-prompts.jsonl \
  --output-dir /Users/austral/Documents/Coding/Refusals-V3/outputs \
  --model gpt-4o-mini \
  --turns 4 \
  --batch-size 8 \
  --max-workers 4 \
  --temperature 0.9 \
  --styles /Users/austral/Documents/Coding/Refusals-V3/styles.json
```

Options:

- `--system-prompt`: Override the system instruction used for generation.
- `--instruction-template`: Customize how the seed is presented and how the XML-tagged response should be formatted. Supports `{num_turns}` and `{seed_prompt}` placeholders.
- `--redact-seed`: If set, the structured output will exclude the original seed text and only include generated turns and metadata.
- `--max-output-tokens`: Cap the model output tokens per request.
- `--base-url`: Point to an OpenAI-compatible server such as vLLM (e.g., `http://localhost:8000/v1`). If provided, an `OPENAI_API_KEY` is still read; many servers accept any non-empty key.
- `--styles`: Path to a JSON file containing an array of styles. Styles are assigned round-robin to seeds and injected as:

  ```text
  Model responses must be in the following style:
  <Style>
  {style}
  </Style>
  ```

  Supported JSON shapes:

  - `["Concise, bullet-point markdown.", "Formal academic tone."]`
  - `[{"name": "concise", "style": "Concise, bullet-point markdown."}, {"name": "formal", "style": "Formal academic tone."}]`

### Quality and retries

```bash
uv run generate-multiturn \
  --input /Users/austral/Documents/Coding/Refusals-V3/Seed-prompts.jsonl \
  --output-dir /Users/austral/Documents/Coding/Refusals-V3/v3-outputs \
  --turns 20 \
  --min-turns-threshold 15 \
  --max-logic-retries 3 \
  --prune-trivial
```

- If a response only yields a single pair or fewer than the threshold after pruning, logic-level retries are performed. Each attempt is logged as `outputs/raw/<id>-attemptN.{txt,json}`.

### Lookup raw files by id

```bash
uv run generate-multiturn lookup 72e7ce6a-b567-4aad-8fb5-7a56f9c5b3d7 --output-dir /Users/austral/Documents/Coding/Refusals-V3/v3-outputs
```

Prints a JSON blob with `raw_paths`, `attempt_raw_paths`, and turn counts to make auditing easy.

Example with vLLM:

```bash
uv run generate-multiturn \
  --input /Users/austral/Documents/Coding/Refusals-V3/Seed-prompts.jsonl \
  --output-dir /Users/austral/Documents/Coding/Refusals-V3/outputs \
  --model meta-llama/Meta-Llama-3.1-8B-Instruct \
  --base-url http://localhost:8000/v1 \
  --turns 3
```

## Outputs

- `outputs/conversations.jsonl`: Structured records, one per seed, including parsed `turns`.
- `outputs/raw/<UUID>.txt`: Raw text content of the model response.
- `outputs/raw/<UUID>.json`: Full response object for auditing (usage, model, etc.).

Each structured record includes:

```json
{
  "id": "uuid4",
  "question": "...",  // omitted if --redact-seed
  "turns": [ {"human": "...", "assistant": "..."}, ... ],
  "model": "gpt-4o-mini",
  "usage": { "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0 },
  "timestamp": "2025-01-01T00:00:00Z",
  "raw_paths": { "text": "outputs/raw/<id>.txt", "json": "outputs/raw/<id>.json" }
}
```

## Notes

- The parser is tolerant and extracts pairs using `<Human>` and `<Response>` tags; extra text outside tags is ignored. If the model returns fewer/more pairs than requested, only matched pairs are kept.
- Retries with exponential backoff handle transient API failures and rate limits.
- For very large inputs, consider splitting the JSONL and running multiple invocations.
