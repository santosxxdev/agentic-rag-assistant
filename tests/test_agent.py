from types import SimpleNamespace

from agentic_rag.agent import Agent
from agentic_rag.tools import ToolRegistry, ToolSpec


def text_block(text):
    return SimpleNamespace(type="text", text=text)


def tool_use_block(tool_id, name, inp):
    return SimpleNamespace(type="tool_use", id=tool_id, name=name, input=inp)


def response(stop_reason, content):
    return SimpleNamespace(stop_reason=stop_reason, content=content)


class ScriptedLLM:
    """Returns pre-programmed responses in order and records requests."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def create(self, *, system, messages, tools, max_tokens):
        self.calls.append({"messages": messages, "tools": tools})
        return self._responses.pop(0)


def _registry_with_echo_tool(recorder):
    registry = ToolRegistry()

    def handler(args):
        recorder.append(args)
        return "CONTEXT: the if-null operator is ??"

    registry.register(
        ToolSpec(
            name="search_knowledge_base",
            description="search",
            input_schema={"type": "object"},
            handler=handler,
        )
    )
    return registry


def test_agent_calls_tool_then_answers():
    called_args = []
    registry = _registry_with_echo_tool(called_args)
    llm = ScriptedLLM(
        [
            response(
                "tool_use",
                [tool_use_block("t1", "search_knowledge_base", {"query": "if-null"})],
            ),
            response("end_turn", [text_block("The if-null operator is `??` [1].")]),
        ]
    )

    agent = Agent(llm, registry)
    result = agent.run("What is the if-null operator?")

    assert "??" in result.answer
    assert result.tool_calls == ["search_knowledge_base"]
    assert result.steps == 2
    assert called_args == [{"query": "if-null"}]
    # The second request must include the tool_result fed back to the model.
    second_msgs = llm.calls[1]["messages"]
    tool_results = [
        item
        for m in second_msgs
        if isinstance(m["content"], list)
        for item in m["content"]
        if isinstance(item, dict) and item.get("type") == "tool_result"
    ]
    assert len(tool_results) == 1
    assert tool_results[0]["tool_use_id"] == "t1"


def test_agent_answers_without_tools():
    registry = _registry_with_echo_tool([])
    llm = ScriptedLLM([response("end_turn", [text_block("Direct answer.")])])
    result = Agent(llm, registry).run("hello")
    assert result.answer == "Direct answer."
    assert result.tool_calls == []
    assert result.steps == 1


def test_agent_respects_max_steps_guard():
    registry = _registry_with_echo_tool([])
    # Always asks for a tool -> would loop forever without the guard.
    always_tool = [
        response("tool_use", [tool_use_block(f"t{i}", "search_knowledge_base", {})])
        for i in range(10)
    ]
    llm = ScriptedLLM(always_tool)
    result = Agent(llm, registry, max_steps=3).run("loop?")
    assert result.steps == 3
    # 3 tool-use rounds + 1 final no-tools request = 4 LLM calls
    assert len(llm.calls) == 4
    assert llm.calls[-1]["tools"] == []
