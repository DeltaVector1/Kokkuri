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


# Embedded prompt template for transcript tag extraction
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
def generate_tags_with_retries(
    *,
    client: OpenAI,
    model: str,
    transcript: str,
    game_name: str,
    temperature: float = 0.8,
    top_p: float = 0.9,
    max_output_tokens: int = 8192,
):
    """Generate tag list for a transcript with retry logic.
    
    Args:
        client: OpenAI client instance
        model: Model identifier
        transcript: Video transcript text
        game_name: Name of the game being discussed
        temperature: Sampling temperature
        top_p: Top-p sampling parameter
        max_output_tokens: Maximum output token limit
        
    Returns:
        Completion object from the API
    """
    # Format the prompt with the transcript and game name
    user_prompt = TRANSCRIPT_TAG_PROMPT_TEMPLATE.format(
        game_name=game_name,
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
