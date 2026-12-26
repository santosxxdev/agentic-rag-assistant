"""Runtime configuration, read from environment variables / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional dependency; config still works without it
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv is optional
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KNOWLEDGE_DIR = PROJECT_ROOT / "data" / "knowledge"
DEFAULT_INDEX_DIR = PROJECT_ROOT / "data" / "index"


@dataclass(frozen=True)
class Config:
    api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    model: str = field(
        default_factory=lambda: os.getenv("AGENTIC_RAG_MODEL", "claude-sonnet-4-5")
    )
    embedder: str = field(
        default_factory=lambda: os.getenv("AGENTIC_RAG_EMBEDDER", "hashing")
    )
    knowledge_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("AGENTIC_RAG_KNOWLEDGE_DIR", str(DEFAULT_KNOWLEDGE_DIR))
        )
    )
    index_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("AGENTIC_RAG_INDEX_DIR", str(DEFAULT_INDEX_DIR))
        )
    )
    max_tokens: int = 1024

    # Optional MCP server to expose as agent tools.
    mcp_server_cmd: str = field(default_factory=lambda: os.getenv("MCP_SERVER_CMD", ""))
    mcp_server_args: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            a for a in os.getenv("MCP_SERVER_ARGS", "").split() if a
        )
    )

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)

    @property
    def has_mcp(self) -> bool:
        return bool(self.mcp_server_cmd)
