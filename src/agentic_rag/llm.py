"""LLM client abstraction + an Anthropic implementation.

The agent depends only on the :class:`LLMClient` protocol, so it can be driven
by a scripted fake in tests without the network or an API key.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class LLMClient(Protocol):
    def create(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[dict],
        max_tokens: int,
    ) -> Any:
        """Return a response exposing ``.stop_reason`` and ``.content`` blocks."""
        ...


class AnthropicLLM:
    """Thin wrapper over the official ``anthropic`` SDK."""

    def __init__(self, api_key: str, model: str) -> None:
        if not api_key:
            raise ValueError("An Anthropic API key is required for generation.")
        from anthropic import Anthropic  # imported lazily

        self._client = Anthropic(api_key=api_key)
        self._model = model

    def create(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[dict],
        max_tokens: int,
    ) -> Any:
        return self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            system=system,
            tools=tools,
            messages=messages,
        )
