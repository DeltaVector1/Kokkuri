import re
from typing import Optional


def extract_entry(text: str) -> Optional[str]:
    """Extract content from <entry></entry> XML block.
    
    Handles models that might add <think> or other tags by specifically
    looking for the entry we want.
    
    Args:
        text: Raw model output text
        
    Returns:
        Content between <entry></entry> tags, stripped of whitespace, or None if not found
    """
    if not text:
        return None
    
    # Remove <think> blocks that some models add
    cleaned = re.sub(r"<\s*think\s*>[\s\S]*?<\s*/\s*think\s*>", "", text, flags=re.IGNORECASE)
    
    # Look for <entry>...</entry> content
    entry_re = re.compile(r"<\s*entry\s*>\s*(.*?)\s*<\s*/\s*entry\s*>", flags=re.DOTALL | re.IGNORECASE)
    match = entry_re.search(cleaned)
    
    if match:
        return match.group(1).strip()
    
    return None
