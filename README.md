# Kokkuri

API data generation scaffolding library with extensions for common generation tasks.

## Overview

Kokkuri provides a core library for handling API interactions, batching, retries, and I/O operations, along with optional extensions for specific data generation tasks.

### Core Library

The core library (`kokkuri.core`) provides:

- **API Management**: OpenAI client wrapper with retry logic, model auto-detection, and custom endpoint support
- **Batch Processing**: Parallel and sequential processing with configurable concurrency
- **I/O Utilities**: JSONL reading/writing, raw file management (text + JSON dumps)
- **Configuration**: API credentials loading from files or environment, style/template loading

### Extensions

- **`generate-multiturn`**: Generate multi-turn conversations from seed prompts
- **`generate-transcript-list`**: Extract topic tags from video transcripts
- **`generate-encyclopedia-entries`**: Generate Wikipedia-style encyclopedia entries

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd Kokkuri

# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv sync
```

## Prerequisites

- Python 3.10+
- `OPENAI_API_KEY` environment variable set (or provided via API credentials file)

```bash
export OPENAI_API_KEY="sk-..."
```

## Usage

### Multi-turn Conversation Generation

Generate realistic multi-turn conversations from seed prompts:

```bash
uv run generate-multiturn \
  --input seeds.jsonl \
  --output-dir outputs \
  --model gpt-4o-mini \
  --turns 4 \
  --batch-size 8 \
  --max-workers 4
```

From HuggingFace datasets:

```bash
uv run generate-multiturn from-hf \
  --dataset anthracite-org/kalo-opus-instruct-22k-no-refusal \
  --limit 100 \
  --turns 3
```

### Transcript Tag Extraction

Extract topic tags from video transcripts:

```bash
uv run generate-transcript-list \
  --input transcripts.jsonl \
  --api-creds api_creds.json \
  --output-dir outputs
```

### Encyclopedia Entry Generation

Generate encyclopedia entries from transcripts and tags:

```bash
uv run generate-encyclopedia-entries \
  --transcripts transcripts.jsonl \
  --tags tags.jsonl \
  --api-creds api_creds.json \
  --output-dir outputs
```

## Core Library Usage

You can also use Kokkuri as a library in your own projects:

```python
from kokkuri.core import (
    ApiCredentials,
    GenerationContext,
    RawOutputManager,
    create_client,
    ensure_output_dirs,
    read_jsonl,
    write_jsonl,
)

# Load credentials from environment
creds = ApiCredentials.from_env(model="gpt-4o-mini")
client = create_client(base_url=creds.base_url, api_key=creds.api_key)

# Set up generation context
ctx = GenerationContext(
    model=creds.model,
    client=client,
    system_prompt="You are a helpful assistant.",
    temperature=0.7,
    max_tokens=2048,
)

# Generate content
result = ctx.generate("Write a short story about a robot.")

# Manage outputs
raw_dir, structured_dir = ensure_output_dirs(Path("outputs"))
raw_manager = RawOutputManager(raw_dir)
```

## Architecture

```
src/kokkuri/
├── __init__.py
├── core/                    # Core scaffolding library
│   ├── api.py              # API client, retry logic, batching
│   ├── io.py               # JSONL I/O, raw file management
│   └── config.py           # Configuration utilities
└── extensions/             # Domain-specific extensions
    ├── multiturn/          # Multi-turn conversation generation
    ├── transcriptlist/     # Tag extraction from transcripts
    └── encyclopedia/       # Encyclopedia entry generation
```

## Configuration

### API Credentials File

For extensions that require API credentials from a file:

```json
{
  "base_url": "https://api.openai.com/v1",
  "api_key": "sk-...",
  "model": "gpt-4o-mini"
}
```

### Styles File

For multi-turn generation with style injection:

```json
[
  "Concise, bullet-point markdown.",
  {
    "name": "formal",
    "style": "Formal academic tone with citations."
  }
]
```

## Output Format

All extensions produce structured JSONL output with raw response files:

- `outputs/<name>.jsonl`: Structured records with parsed content
- `outputs/raw/<uuid>.txt`: Raw model response text
- `outputs/raw/<uuid>.json`: Full API response object

## Development

```bash
# Run linter
uv run ruff check src/

# Format code
uv run ruff format src/

# Type checking
uv run mypy src/
```

## License

MIT
