"""Tool abstraction shared by local tools and MCP-provided tools.

A :class:`ToolSpec` is provider-agnostic: the agent turns the registry into
Anthropic tool definitions and dispatches tool calls by name, without caring
whether a tool is implemented in-process (the RAG retriever) or comes from an
external MCP server.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .retriever import Retriever


@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict
    handler: Callable[[dict], str]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, tool: ToolSpec) -> None:
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._tools)

    def to_anthropic(self) -> list[dict]:
        """Anthropic tool-definition format."""
        return [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.input_schema,
            }
            for t in self._tools.values()
        ]

    def call(self, name: str, arguments: dict) -> str:
        tool = self._tools.get(name)
        if tool is None:
            return f"Error: unknown tool '{name}'."
        try:
            return tool.handler(arguments or {})
        except Exception as e:  # surface tool errors back to the model
            return f"Error running tool '{name}': {e}"


def make_rag_tool(retriever: Retriever, *, default_k: int = 4) -> ToolSpec:
    """Expose the RAG retriever as a tool the agent can choose to call."""

    def handler(args: dict) -> str:
        query = str(args.get("query", "")).strip()
        if not query:
            return "Error: 'query' is required."
        k = int(args.get("k", default_k))
        chunks = retriever.retrieve(query, k=k)
        return Retriever.format_context(chunks)

    return ToolSpec(
        name="search_knowledge_base",
        description=(
            "Search the knowledge base for passages relevant to a question. "
            "Returns numbered, cited context. Call this before answering any "
            "factual question about the indexed documents."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look up."},
                "k": {
                    "type": "integer",
                    "description": "How many passages to return (default 4).",
                },
            },
            "required": ["query"],
        },
        handler=handler,
    )
