"""Core I/O utilities for JSONL and raw file management."""

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


@dataclass
class RawOutputPaths:
    """Paths to raw output files."""

    text: Path
    json: Path


@dataclass
class RawOutput:
    """Container for raw output data."""

    id: str
    text_content: str
    json_data: Any
    attempt_raw_outputs: list = field(default_factory=list)


class RawOutputManager:
    """Manages writing raw output files (text + JSON)."""

    def __init__(self, raw_dir: Path):
        """Initialize with a directory for raw outputs.

        Args:
            raw_dir: Directory to write raw outputs
        """
        self.raw_dir = raw_dir
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def write(
        self,
        output: RawOutput,
    ) -> RawOutputPaths:
        """Write raw output to files.

        Args:
            output: RawOutput containing id, text content, and JSON data

        Returns:
            RawOutputPaths with paths to written files
        """
        text_path = self.raw_dir / f"{output.id}.txt"
        json_path = self.raw_dir / f"{output.id}.json"

        # Write text content
        if output.text_content:
            try:
                text_path.write_text(output.text_content, encoding="utf-8")
            except Exception:
                pass

        # Write JSON data
        if output.json_data:
            try:
                if hasattr(output.json_data, "model_dump_json"):
                    json_path.write_text(output.json_data.model_dump_json(indent=2), encoding="utf-8")
                else:
                    json_path.write_text(json.dumps(output.json_data, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass

        return RawOutputPaths(text=text_path, json=json_path)

    def write_attempt(
        self,
        output_id: str,
        attempt_number: int,
        text_content: str,
        json_data: Dict[str, Any],
    ) -> RawOutputPaths:
        """Write an attempt output to files with attempt suffix.

        Args:
            output_id: Base output ID
            attempt_number: Attempt number for suffix
            text_content: Text content to write
            json_data: JSON data to write

        Returns:
            RawOutputPaths with paths to written files
        """
        text_path = self.raw_dir / f"{output_id}-attempt{attempt_number}.txt"
        json_path = self.raw_dir / f"{output_id}-attempt{attempt_number}.json"

        # Write text content
        if text_content:
            try:
                text_path.write_text(text_content, encoding="utf-8")
            except Exception:
                pass

        # Write JSON data
        if json_data:
            try:
                if hasattr(json_data, "model_dump_json"):
                    json_path.write_text(json_data.model_dump_json(indent=2), encoding="utf-8")
                else:
                    json_path.write_text(json.dumps(json_data, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                try:
                    json_path.write_text(json.dumps(json_data, ensure_ascii=False, indent=2), encoding="utf-8")
                except Exception:
                    pass

        return RawOutputPaths(text=text_path, json=json_path)


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    """Read JSONL file line by line.

    Args:
        path: Path to JSONL file

    Yields:
        Dict objects parsed from each line
    """
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line_strip = line.strip()
            if not line_strip:
                continue
            try:
                yield json.loads(line_strip)
            except json.JSONDecodeError:
                continue


def write_jsonl(path: Path, records: Iterable[Dict[str, Any]], mode: str = "a") -> None:
    """Write records to JSONL file.

    Args:
        path: Path to output file
        records: Iterable of dict records to write
        mode: File open mode (default: "a" for append)
    """
    with path.open(mode, encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def ensure_output_dirs(base_dir: Path) -> tuple[Path, Path]:
    """Create output directory structure.

    Args:
        base_dir: Base directory for outputs

    Returns:
        Tuple of (raw_dir, structured_dir)
    """
    raw_dir = base_dir / "raw"
    structured_dir = base_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    structured_dir.mkdir(parents=True, exist_ok=True)
    return raw_dir, structured_dir


def completion_to_json_dict(completion: Any) -> Dict[str, Any]:
    """Convert an OpenAI completion object to a JSON-serializable dict.

    Args:
        completion: OpenAI completion object

    Returns:
        JSON-serializable dict representation
    """
    if completion is None:
        return {}

    if hasattr(completion, "model_dump"):
        return completion.model_dump()
    elif hasattr(completion, "__dict__"):
        return dict(completion.__dict__)
    else:
        return {"raw": str(completion)}
