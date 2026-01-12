import re
from typing import List, Dict, Optional, Tuple


_HUMAN_RE = re.compile(r"<Human>\s*(.*?)\s*</Human>", flags=re.DOTALL | re.IGNORECASE)
_RESPONSE_RE = re.compile(r"<Response>\s*(.*?)\s*</Response>", flags=re.DOTALL | re.IGNORECASE)


def extract_turn_pairs(text: str, expected_pairs: Optional[int] = None) -> List[Dict[str, str]]:
    """Lenient extraction: pairs up independent Human/Response blocks by index.

    Retained for compatibility; prefer extract_turn_pairs_strict for malformed outputs.
    """
    if not text:
        return []
    humans = _HUMAN_RE.findall(text)
    responses = _RESPONSE_RE.findall(text)
    count = min(len(humans), len(responses))
    if expected_pairs is not None:
        count = min(count, expected_pairs)
    pairs: List[Dict[str, str]] = []
    for i in range(count):
        pairs.append({"human": humans[i].strip(), "assistant": responses[i].strip()})
    return pairs


def extract_turn_pairs_strict(text: str, expected_pairs: Optional[int] = None) -> List[Dict[str, str]]:
    """Strict, state-machine parser for XML-like tags with robustness to junk.

    - Strips <think>...</think> blocks.
    - Ignores any text before the first <Human>.
    - Requires ordered pairs: <Human>...</Human> then <Response>...</Response>.
    - If nested or repeated opening tags appear, resets to the latest opening.
    - Stops when expected_pairs is reached, if provided.
    """
    if not text:
        return []

    # Remove <think> blocks and code fences that sometimes get injected
    cleaned = re.sub(r"<\s*think\s*>[\s\S]*?<\s*/\s*think\s*>", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"```[\s\S]*?```", "", cleaned)

    tag_re = re.compile(r"<\s*(/)?\s*(Human|Response)\s*>", flags=re.IGNORECASE)

    state = "await_human_open"
    human_start = None
    response_start = None
    pairs: List[Dict[str, str]] = []

    for m in tag_re.finditer(cleaned):
        is_close = m.group(1) is not None
        tag = m.group(2).lower()
        idx = m.end()

        if state == "await_human_open":
            if not is_close and tag == "human":
                human_start = idx
                state = "await_human_close"
            else:
                # Ignore anything else
                continue
        elif state == "await_human_close":
            if not is_close and tag == "human":
                # Restart: take the latest opening
                human_start = idx
            elif is_close and tag == "human" and human_start is not None:
                # Capture human content
                human_text = cleaned[human_start : m.start()].strip()
                # Reset if empty, else advance
                state = "await_response_open"
                response_start = None
                current_human = human_text
            else:
                # Other tags ignored until human closes
                continue
        elif state == "await_response_open":
            if not is_close and tag == "response":
                response_start = idx
                state = "await_response_close"
            elif not is_close and tag == "human":
                # A new human started before response closed; restart pair
                human_start = idx
                state = "await_human_close"
            else:
                continue
        elif state == "await_response_close":
            if not is_close and tag == "response":
                # Restart response block from latest open
                response_start = idx
            elif is_close and tag == "response" and response_start is not None:
                response_text = cleaned[response_start : m.start()].strip()
                pairs.append({"human": current_human, "assistant": response_text})
                if expected_pairs is not None and len(pairs) >= expected_pairs:
                    break
                state = "await_human_open"
                human_start = None
                response_start = None
            elif not is_close and tag == "human":
                # Malformed: a new human before closing response; drop and restart
                human_start = idx
                state = "await_human_close"
            else:
                continue

    return pairs


def prune_trivial_turns(pairs: List[Dict[str, str]]) -> Tuple[List[Dict[str, str]], int]:
    """Remove turns where either side is trivial (e.g., just "...").

    Returns filtered list and count of pruned pairs.
    """
    if not pairs:
        return [], 0
    def is_trivial(s: str) -> bool:
        txt = (s or "").strip()
        return txt == "..."

    pruned: List[Dict[str, str]] = []
    removed = 0
    for p in pairs:
        if is_trivial(p.get("human", "")) or is_trivial(p.get("assistant", "")):
            removed += 1
        else:
            pruned.append(p)
    return pruned, removed



