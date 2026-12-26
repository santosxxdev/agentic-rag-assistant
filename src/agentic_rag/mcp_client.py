"""Synchronous bridge to an MCP server, exposing its tools as :class:`ToolSpec`.

The MCP Python SDK is async. To keep the agent loop simple and synchronous,
this runs a dedicated asyncio event loop on a background thread, keeps one
``ClientSession`` open for the provider's lifetime, and marshals ``list_tools``
/ ``call_tool`` across threads. This lets a Python agent drive a server written
in any language (e.g. the companion TypeScript ``flutter-devtools-mcp``).
"""
from __future__ import annotations

import asyncio
import threading
from concurrent.futures import Future

from .tools import ToolSpec


class McpToolProvider:
    def __init__(self, command: str, args: list[str]) -> None:
        self._command = command
        self._args = list(args)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session = None
        self._ready = threading.Event()
        self._stop = asyncio.Event()
        self._start_error: BaseException | None = None

    # ---- lifecycle -----------------------------------------------------
    def start(self) -> None:
        self._thread = threading.Thread(target=self._thread_main, daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=30):
            raise TimeoutError("MCP server did not become ready in time.")
        if self._start_error is not None:
            raise self._start_error

    def _thread_main(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._serve())
        except BaseException as e:  # record failures so start() can re-raise
            self._start_error = e
            self._ready.set()
        finally:
            self._loop.close()

    async def _serve(self) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        self._stop = asyncio.Event()
        params = StdioServerParameters(command=self._command, args=self._args)
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                self._session = session
                self._ready.set()
                await self._stop.wait()

    def close(self) -> None:
        if self._loop and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._stop.set)
        if self._thread:
            self._thread.join(timeout=10)

    def __enter__(self) -> "McpToolProvider":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- cross-thread helpers -----------------------------------------
    def _submit(self, coro) -> Future:
        assert self._loop is not None
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    # ---- public API ----------------------------------------------------
    def list_tools(self) -> list[ToolSpec]:
        result = self._submit(self._session.list_tools()).result(timeout=30)
        specs: list[ToolSpec] = []
        for tool in result.tools:
            specs.append(
                ToolSpec(
                    name=tool.name,
                    description=tool.description or "",
                    input_schema=tool.inputSchema or {"type": "object"},
                    handler=self._make_handler(tool.name),
                )
            )
        return specs

    def _make_handler(self, tool_name: str):
        def handler(arguments: dict) -> str:
            result = self._submit(
                self._session.call_tool(tool_name, arguments)
            ).result(timeout=60)
            return self._render(result)

        return handler

    @staticmethod
    def _render(result) -> str:
        parts: list[str] = []
        for item in getattr(result, "content", []) or []:
            text = getattr(item, "text", None)
            if text is not None:
                parts.append(text)
        return "\n".join(parts) if parts else "(tool returned no text content)"
