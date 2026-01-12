import re
from typing import Optional


def extract_tags(text: str) -> Optional[str]:
    """Extract content from <tags></tags> XML block.
    
    Handles models that might add <think> or other tags by specifically
    looking for the tags we want.
    
    Args:
        text: Raw model output text
        
    Returns:
        Content between <tags></tags> tags, stripped of whitespace, or None if not found
    """
    if not text:
        return None
    
    # Remove <think> blocks that some models add
    cleaned = re.sub(r"<\s*think\s*>[\s\S]*?<\s*/\s*think\s*>", "", text, flags=re.IGNORECASE)
    
    # Look for <tags>...</tags> content
    tags_re = re.compile(r"<\s*tags\s*>\s*(.*?)\s*<\s*/\s*tags\s*>", flags=re.DOTALL | re.IGNORECASE)
    match = tags_re.search(cleaned)
    
    if match:
        return match.group(1).strip()
    
    return None
