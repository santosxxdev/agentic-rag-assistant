"""Command-line interface: ingest, retrieve, ask, eval."""
from __future__ import annotations

import argparse
import sys

from .config import Config
from .ingest import ingest
from .retriever import Retriever
from .tools import ToolRegistry, make_rag_tool


def _cmd_ingest(cfg: Config, args: argparse.Namespace) -> int:
    n = ingest(cfg.knowledge_dir, cfg.index_dir)
    print(f"Indexed {n} chunks from {cfg.knowledge_dir} -> {cfg.index_dir}")
    return 0


def _cmd_retrieve(cfg: Config, args: argparse.Namespace) -> int:
    retriever = Retriever.from_index(cfg.index_dir, embedder_name=cfg.embedder)
    chunks = retriever.retrieve(args.query, k=args.k)
    if not chunks:
        print("No results. Did you run `ingest`?")
        return 1
    for i, c in enumerate(chunks, start=1):
        print(f"[{i}] score={c.score:.3f}  source={c.source}")
        print(f"    {c.text[:200]}{'…' if len(c.text) > 200 else ''}\n")
    return 0


def _cmd_ask(cfg: Config, args: argparse.Namespace) -> int:
    if not cfg.has_api_key:
        print(
            "ERROR: ANTHROPIC_API_KEY is not set. Generation needs a key.\n"
            "Tip: `retrieve` works without one.",
            file=sys.stderr,
        )
        return 2

    from .agent import Agent
    from .llm import AnthropicLLM

    retriever = Retriever.from_index(cfg.index_dir, embedder_name=cfg.embedder)
    registry = ToolRegistry()
    registry.register(make_rag_tool(retriever))

    mcp_provider = None
    if cfg.has_mcp:
        from .mcp_client import McpToolProvider

        mcp_provider = McpToolProvider(cfg.mcp_server_cmd, list(cfg.mcp_server_args))
        mcp_provider.start()
        for tool in mcp_provider.list_tools():
            registry.register(tool)
        print(f"(MCP tools available: {', '.join(registry.names())})", file=sys.stderr)

    try:
        agent = Agent(AnthropicLLM(cfg.api_key, cfg.model), registry)
        result = agent.run(args.query)
    finally:
        if mcp_provider is not None:
            mcp_provider.close()

    print(result.answer)
    if result.tool_calls:
        print(f"\n[tools used: {', '.join(result.tool_calls)}]", file=sys.stderr)
    return 0


def _cmd_eval(cfg: Config, args: argparse.Namespace) -> int:
    from .config import PROJECT_ROOT

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from evals.run_evals import main as run_evals_main

    return run_evals_main(judge=args.judge)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentic-rag", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest", help="Build and persist the vector index.")

    p_ret = sub.add_parser("retrieve", help="Show retrieved chunks (no API key).")
    p_ret.add_argument("query")
    p_ret.add_argument("-k", type=int, default=4, help="Number of chunks.")

    p_ask = sub.add_parser("ask", help="Ask the agent (RAG + tools; needs a key).")
    p_ask.add_argument("query")

    p_eval = sub.add_parser("eval", help="Run the evaluation suite.")
    p_eval.add_argument(
        "--judge",
        action="store_true",
        help="Also run the LLM-judge answer eval (needs a key).",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = Config()
    dispatch = {
        "ingest": _cmd_ingest,
        "retrieve": _cmd_retrieve,
        "ask": _cmd_ask,
        "eval": _cmd_eval,
    }
    return dispatch[args.command](cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
