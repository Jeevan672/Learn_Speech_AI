"""Programmatic access to the verified primary-source citation registry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_CITATIONS_FILE = Path(__file__).resolve().parents[3] / "docs" / "citations.json"


def load_citations(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load citations dictionary keyed by citation id."""
    target = path or DEFAULT_CITATIONS_FILE
    data = json.loads(target.read_text(encoding="utf-8"))
    return {entry["id"]: entry for entry in data.get("citations", [])}


def format_citation(citation_id: str, path: Path | None = None) -> str:
    """Return a formatted Markdown citation string for a verified citation id."""
    citations = load_citations(path)
    if citation_id not in citations:
        raise KeyError(f"Unknown citation id: {citation_id}")
    entry = citations[citation_id]
    return f"[{entry['title']} ({entry['authors']}, {entry['year']})]({entry['url']})"


def citations_for_chapter(chapter: int, path: Path | None = None) -> list[dict[str, Any]]:
    """Return all citation entries tagged for a given textbook chapter."""
    citations = load_citations(path)
    return [entry for entry in citations.values() if chapter in entry.get("chapters", [])]
