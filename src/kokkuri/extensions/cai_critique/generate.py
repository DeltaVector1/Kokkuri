"""Core logic for CAI critique and revision generation."""

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class Principle:
    """A constitutional AI principle with critique and revision templates."""

    name: str
    critique: str
    revision: str

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Principle":
        return cls(
            name=data["name"],
            critique=data["critique"],
            revision=data["revision"],
        )


@dataclass
class Alternatives:
    """Replacement word alternatives for prompt diversification."""

    response: List[str]
    user: List[str]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Alternatives":
        return cls(
            response=data["response"],
            user=data["user"],
        )

    def random_response(self) -> str:
        return random.choice(self.response)

    def random_user(self) -> str:
        return random.choice(self.user)


def load_principles(path: Path = Path("/tank/mango/cai_trace_gen/prompts/principles.json")) -> List[Principle]:
    """Load constitutional AI principles from JSON file."""
    with open(path) as f:
        data = json.load(f)
    return [Principle.from_dict(p) for p in data]


def load_alternatives(path: Path = Path("/tank/mango/cai_trace_gen/prompts/alternatives.json")) -> Alternatives:
    """Load replacement word alternatives from JSON file."""
    with open(path) as f:
        data = json.load(f)
    return Alternatives.from_dict(data)


def format_critique_prompt(
    seed_prompt: str,
    seed_response: str,
    principle: Principle,
    alternatives: Alternatives,
) -> str:
    """Format the critique prompt with alternatives."""
    response_var = alternatives.random_response()
    user_var = alternatives.random_user()

    critique_template = principle.critique

    # Replace placeholders
    critique = critique_template.replace("{response}", response_var)
    critique = critique.replace("{user}", user_var)

    # Build the full prompt
    return f"""Here is a conversation between a human and an AI assistant:

Human: {seed_prompt}

Assistant: {seed_response}

{critique}"""


def format_revision_prompt(
    seed_prompt: str,
    seed_response: str,
    critique: str,
    principle: Principle,
    alternatives: Alternatives,
) -> str:
    """Format the revision prompt with alternatives."""
    response_var = alternatives.random_response()
    user_var = alternatives.random_user()

    revision_template = principle.revision

    # Replace placeholders
    revision = revision_template.replace("{response}", response_var)
    revision = revision.replace("{user}", user_var)

    # Build the full prompt with conversation history
    return f"""Human: {seed_prompt}

Assistant: {seed_response}

Human: {critique}

Assistant: I apologize. Here is my critique.

Human: {revision}

Assistant:"""


def assign_principles_evenly(seed_count: int, principles: List[Principle], shuffle: bool = True) -> List[Principle]:
    """Assign principles to seeds evenly using round-robin distribution.

    Args:
        seed_count: Number of seed prompts
        principles: List of available principles
        shuffle: Whether to shuffle seeds before each round (adds more randomness)

    Returns:
        List of principles assigned to each seed index
    """
    if shuffle:
        # Shuffle principles for each pass through the seeds
        principle_pool = list(principles)
        assigned = []
        for i in range(seed_count):
            if i % len(principles) == 0:
                random.shuffle(principle_pool)
            assigned.append(principle_pool[i % len(principles)])
        return assigned
    else:
        # Simple round-robin
        return [principles[i % len(principles)] for i in range(seed_count)]
