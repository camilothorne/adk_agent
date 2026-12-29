"""Shared helpers that turn search tool calls, results and answers into LTL atoms.

Used by both the offline verifier (`rag_verify`) and the online plugin
(`ltl_plugin`) so that they cannot drift apart.
"""
from __future__ import annotations

import re

SEARCH_TOOLS = frozenset({
    "search_opensearch_bm25",
    "search_opensearch_knn",
    "search_opensearch_hybrid",
})

# Matches "[9869602]" as well as the "[ID: 9869602]" form requested by the prompt.
CITATION_RE = re.compile(r"\[(?:ID:\s*)?([\w\-:.]+)\]")


def call_atoms(tool_name: str, repeated: bool) -> set[str]:
    """Atoms emitted when a search tool is invoked."""
    atoms = {f"call_{tool_name}", "call_search"}
    if repeated:
        atoms.add("repeated_call")
    return atoms


def docs_of(result) -> list[dict]:
    """Extract the document list from a search tool result.

    ADK passes raw tool return values to `after_tool_callback`, which is usually
    a bare list. Event-level function responses wrap it as `{"result": [...]}`.
    A `{"docs": [...]}` dict is also accepted.
    """
    if isinstance(result, list):
        return result
    if isinstance(result, dict):
        for key in ("docs", "result"):
            value = result.get(key)
            if isinstance(value, list):
                return value
    return []


def ids_of(docs: list[dict]) -> set[str]:
    return {str(d["id"]) for d in docs if isinstance(d, dict) and "id" in d}


def cited_ids(text: str) -> set[str]:
    return set(CITATION_RE.findall(text))


def answer_atoms(text: str, retrieved_ids: set[str]) -> set[str] | None:
    """Atoms for a final model text, or None if the text is empty."""
    text = text.strip()
    if not text:
        return None
    if text == "NO_ANSWER":
        return {"abstain"}
    cited = cited_ids(text)
    atoms = {"answer"}
    if not cited or not cited <= retrieved_ids:
        atoms.add("bad_citation")
    return atoms
