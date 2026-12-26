"""The agentic loop: the model plans, calls tools, and composes a final answer.

Flow per turn:
  1. Send system + conversation + tool definitions to the LLM.
  2. While the model asks to use tools (``stop_reason == "tool_use"``), run each
     requested tool via the registry and feed the results back.
  3. When the model stops requesting tools, return its text as the answer.

A hard ``max_steps`` guard prevents infinite tool-calling loops.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .llm import LLMClient
from .tools import ToolRegistry

SYSTEM_PROMPT = (
    "You are a precise assistant with access to tools, including a knowledge-base "
    "search tool. For any factual question about the indexed material, FIRST call "
    "`search_knowledge_base`, then answer **only** from the retrieved context and "
    "cite sources as [n]. If the context does not contain the answer, say so plainly "
    "rather than guessing."
)


@dataclass
class AgentResult:
    answer: str
    tool_calls: list[str] = field(default_factory=list)
    steps: int = 0


class Agent:
    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        *,
        system_prompt: str = SYSTEM_PROMPT,
        max_tokens: int = 1024,
        max_steps: int = 6,
    ) -> None:
        self._llm = llm
        self._registry = registry
        self._system = system_prompt
        self._max_tokens = max_tokens
        self._max_steps = max_steps

    def run(self, question: str) -> AgentResult:
        messages: list[dict] = [{"role": "user", "content": question}]
        tools = self._registry.to_anthropic()
        tool_calls: list[str] = []

        for step in range(1, self._max_steps + 1):
            response = self._llm.create(
                system=self._system,
                messages=messages,
                tools=tools,
                max_tokens=self._max_tokens,
            )

            if getattr(response, "stop_reason", None) != "tool_use":
                return AgentResult(
                    answer=_extract_text(response),
                    tool_calls=tool_calls,
                    steps=step,
                )

            # Record the assistant's tool-use turn, then execute the tools.
            messages.append({"role": "assistant", "content": response.content})
            tool_results = []
            for block in response.content:
                if getattr(block, "type", None) != "tool_use":
                    continue
                tool_calls.append(block.name)
                output = self._registry.call(block.name, dict(block.input or {}))
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": output,
                    }
                )
            messages.append({"role": "user", "content": tool_results})

        # Exhausted the step budget: make one last request without tools.
        final = self._llm.create(
            system=self._system,
            messages=messages
            + [
                {
                    "role": "user",
                    "content": "Provide your best final answer now, without using tools.",
                }
            ],
            tools=[],
            max_tokens=self._max_tokens,
        )
        return AgentResult(
            answer=_extract_text(final), tool_calls=tool_calls, steps=self._max_steps
        )


def _extract_text(response) -> str:
    parts = [
        block.text
        for block in getattr(response, "content", [])
        if getattr(block, "type", None) == "text"
    ]
    return "\n".join(parts).strip() or "(no answer produced)"
