from typing import Optional
from pathlib import Path

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type


# Broadly retry on transient OpenAI exceptions
try:
    from openai import APIConnectionError, RateLimitError, APITimeoutError, APIStatusError
except Exception:  # pragma: no cover - SDK differences
    APIConnectionError = Exception
    RateLimitError = Exception
    APITimeoutError = Exception
    APIStatusError = Exception


# Embedded prompt template for encyclopedia entry generation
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


def read_api_credentials(cred_file: Path) -> dict:
    """Read API credentials from a file.
    
    Expected format:
        base_url="https://..."
        api_key="..."
        model="..."
    
    Args:
        cred_file: Path to credentials file
        
    Returns:
        Dictionary with base_url, api_key, and model
    """
    creds = {}
    with open(cred_file, 'r') as f:
        for line in f:
            line = line.strip()
            if '=' in line:
                key, value = line.split('=', 1)
                # Remove trailing commas first, then strip quotes
                value = value.rstrip(',').strip()
                # Remove surrounding quotes
                if (value.startswith('"') and value.endswith('"')) or \
                   (value.startswith("'") and value.endswith("'")):
                    value = value[1:-1]
                creds[key] = value
    return creds


@retry(
    reraise=True,
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=1, max=20),
    retry=retry_if_exception_type((APIConnectionError, RateLimitError, APITimeoutError, APIStatusError)),
)
def generate_entry_with_retries(
    *,
    client: OpenAI,
    model: str,
    transcript: str,
    game_name: str,
    topic_name: str,
    temperature: float = 0.8,
    top_p: float = 0.9,
    max_output_tokens: int = 8192,
):
    """Generate encyclopedia entry for a topic with retry logic.
    
    Args:
        client: OpenAI client instance
        model: Model identifier
        transcript: Video transcript text
        game_name: Name of the game being discussed
        topic_name: Name of the topic to create an entry for
        temperature: Sampling temperature
        top_p: Top-p sampling parameter
        max_output_tokens: Maximum output token limit
        
    Returns:
        Completion object from the API
    """
    # Format the prompt with the transcript, game name, and topic
    user_prompt = ENCYCLOPEDIA_ENTRY_PROMPT_TEMPLATE.format(
        game_name=game_name,
        topic_name=topic_name,
        transcript=transcript
    )
    
    return client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_output_tokens,
    )
