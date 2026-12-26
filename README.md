# Agentic RAG Assistant

A compact but complete AI-engineering project that brings together the three
things production LLM systems are built on:

1. RAG: retrieval-augmented generation over a local document store (chunking,
   embeddings, vector search, cited context).
2. Agent and MCP: a tool-using agent loop where the model decides when to search,
   and can also call tools from an external MCP server written in another
   language.
3. Evals: a reproducible evaluation suite that measures retrieval and answer
   quality and gates on a quality threshold.

It is written in Python, keeps dependencies light, and runs offline: ingestion,
retrieval, the test suite and the retrieval evals need no API key, because a
deterministic hashing embedder stands in for a hosted embedding model. A key is
only required to generate answers.

## How it is built

- Honest, measurable, offline-first. The default embedder is a transparent
  hashing embedder, so anyone can clone and run the whole pipeline, evals
  included, with no setup. Swapping in a semantic API embedder is a one-class
  change (an `Embedder` subclass); nothing else in the pipeline changes.
- The agent owns the control flow. It is not a hard-coded "retrieve then stuff
  into the prompt" chain. The model gets a `search_knowledge_base` tool and
  decides when to call it, how to phrase the query, and when it has enough to
  answer, with a `max_steps` guard against runaway loops.
- The MCP integration is real. A synchronous bridge runs the async MCP SDK on a
  background event loop, so this Python agent can drive a server written in
  another language, for example the companion Dart project
  [flutter-devtools-mcp](https://github.com/santosxxdev/flutter-devtools-mcp).
- Evals gate quality. `run_evals` reports Recall@k, Precision@k and MRR and exits
  non-zero below a threshold, so it can run in CI.

## Architecture

```
question -> Agent (loop + guard) <-> LLM (Anthropic)
                 |
                 | dispatch by name
        ---------+-----------------
        |                         |
  search_knowledge_base      MCP tools (optional)
  (RAG tool)                 via stdio bridge
        |
  Retriever -> VectorStore (cosine) <- Embedder <- Chunker <- documents
```

Pipeline modules (`src/agentic_rag/`):

| Module | Responsibility |
| --- | --- |
| `chunking.py` | Word-bounded, overlapping chunks. |
| `embeddings.py` | `Embedder` base class + deterministic `HashingEmbedder`. |
| `vector_store.py` | In-memory cosine search + .npy/JSON persistence. |
| `ingest.py` | documents to chunks to vectors to index. |
| `retriever.py` | query to top-k cited chunks. |
| `tools.py` | Provider-agnostic `ToolSpec`/`ToolRegistry` + the RAG tool. |
| `mcp_client.py` | Sync bridge exposing MCP server tools to the agent. |
| `llm.py` | `LLMClient` protocol + Anthropic implementation. |
| `agent.py` | The tool-use loop. |
| `cli.py` | `ingest` / `retrieve` / `ask` / `eval`. |

## Quickstart

```bash
git clone https://github.com/santosxxdev/agentic-rag-assistant.git
cd agentic-rag-assistant
python -m venv .venv && . .venv/Scripts/activate   # Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
```

Build the index (no key needed):

```bash
python -m agentic_rag.cli ingest
```

Inspect retrieval (no key needed):

```bash
python -m agentic_rag.cli retrieve "how does bloc manage state" -k 3
```

Run the evals (no key needed):

```bash
python evals/run_evals.py
```

Ask the agent (needs a key):

```bash
cp .env.example .env        # then put your ANTHROPIC_API_KEY in it
python -m agentic_rag.cli ask "What is the if-null operator in Dart, and when do I use late?"
```

Optionally give the agent MCP tools by pointing it at any MCP server, for example
the companion Dart server:

```bash
export MCP_SERVER_CMD=dart
export MCP_SERVER_ARGS="run ../flutter-devtools-mcp/bin/flutter_devtools_mcp.dart"
python -m agentic_rag.cli ask "Generate a Dart model named Product with id:int and price:double"
```

The agent discovers the server's tools via `tools/list` and calls them.

## Evaluation

`python evals/run_evals.py` builds a fresh index and scores retrieval against
`evals/dataset.jsonl`:

```
Retrieval (8 questions, k=4)
Mean Recall@4: 0.875  |  Precision@4: 0.375  |  MRR: 0.875
Result: PASS (threshold Recall@4 >= 0.80)
```

The suite is honest about its limits. With the lightweight offline hashing
embedder, one lexically-sparse question is missed (Recall 0.875, not 1.0). That
is the point of an eval: it measures the system rather than assuming it is
perfect, and a semantic embedder would be expected to close the gap.

Add `--judge` (with a key) to also generate grounded answers and score keyword
faithfulness against expected facts.

## Tests

```bash
pytest
```

26 unit tests cover embeddings, chunking, the vector store (including a
persistence round-trip), retrieval over the sample corpus, the eval metrics, and
the agent loop (driven by a scripted fake LLM, so no network is needed).

## Tech stack

- Python 3.10+, numpy
- anthropic for LLM generation
- mcp for the Model Context Protocol client
- pytest for tests
- A deterministic hashing embedder (no model download) with a pluggable
  `Embedder` interface for semantic or API embeddings.

## Author

Mohamed Abdelfattah Ali, Flutter and AI-focused Developer.
GitHub: [@santosxxdev](https://github.com/santosxxdev)

## License

MIT. See [LICENSE](LICENSE).
