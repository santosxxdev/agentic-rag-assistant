# Model Context Protocol (MCP)

The Model Context Protocol (MCP) is an open standard for connecting AI
applications to external tools and data sources. It defines how a **client**
(the AI app) talks to a **server** (which exposes capabilities).

## Primitives
- **Tools** — functions the model can call to take actions or fetch data.
- **Resources** — readable data the server exposes (files, records).
- **Prompts** — reusable prompt templates the server offers.

## Transport
MCP messages are JSON-RPC 2.0. The most common transport is **stdio**, where the
client launches the server as a subprocess and exchanges newline-delimited JSON
over standard input/output. A streamable HTTP transport is also defined.

## Why it matters
Because MCP is language-agnostic, a client written in one language (for example a
Python agent) can use a server written in another (for example TypeScript). This
decouples tool implementations from the model and makes capabilities reusable
across different AI applications.

## Handshake
A session begins with an `initialize` request, after which the client sends an
`initialized` notification. The client then calls `tools/list` to discover tools
and `tools/call` to invoke one.
