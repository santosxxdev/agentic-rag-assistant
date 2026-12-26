# Agentic RAG Assistant

A compact but complete **AI engineering** project that brings together the three
things production LLM systems are built on:

1. **RAG** — retrieval-augmented generation over a local document store
   (chunking → embeddings → vector search → cited context).
2. **Agent + MCP** — a tool-using agent loop where the model decides when to
   search, and can call tools from an external **MCP server** (any language).
3. **Evals** — a reproducible evaluation suite that measures retrieval and
   answer quality, and **gates** on a quality threshold.

Written in **Python**, dependency-light, and **runnable offline**: ingestion,
retrieval, the test suite and the retrieval evals need **no API key** (a
deterministic hashing embedder stands in for a hosted embedding model). A key is
required only to *generate* answers.

---

## 🧠 Why it's built this way

- **Honest, measurable, offline-first.** The embedder is a transparent hashing
  embedder so anyone can clone and run the whole pipeline — including evals —
  with zero setup. Swapping in a semantic API embedder is a one-class change
  (`Embedder` subclass); nothing else in the pipeline changes.
- **The agent owns the control flow.** It isn't a hard-coded "retrieve → stuff
  into prompt" chain. The model is given a `search_knowledge_base` tool and
  decides when to call it, how to phrase the query, and when it has enough to
  answer — with a `max_steps` guard against runaway loops.
- **MCP is real, not a buzzword.** A synchronous bridge runs the async MCP SDK
  on a background event loop, so this Python agent can drive a server written in
  **any** language — e.g. the companion TypeScript
  [`flutter-devtools-mcp`](https://github.com/santosxxdev/flutter-devtools-mcp).
- **Evals gate quality.** `run_evals` reports Recall@k / Precision@k / MRR and
  exits non-zero below a threshold, so it can run in CI.

---

## 🏗️ Architecture

```
          ┌──────────────┐   plans & calls tools   ┌────────────────────┐
question →│    Agent     │────────────────────────▶│   LLM (Anthropic)  │
          │  (loop +     │◀────────────────────────│                    │
          │   guard)     │     tool_use / text      └────────────────────┘
          └──────┬───────┘
                 │ dispatch by name
        ┌────────┴─────────────────────────────┐
        ▼                                       ▼
┌───────────────────┐                 ┌──────────────────────┐
│ search_knowledge  │                 │   MCP tools (opt.)    │
│ _base  (RAG tool) │                 │  via stdio bridge     │
└─────────┬─────────┘                 └──────────────────────┘
          ▼
  Retriever → VectorStore (cosine) ← Embedder ← Chunker ← documents
```

**Pipeline modules** (`src/agentic_rag/`):

| Module            | Responsibility                                            |
| ----------------- | --------------------------------------------------------- |
| `chunking.py`     | Word-bounded, overlapping chunks.                         |
| `embeddings.py`   | `Embedder` ABC + deterministic `HashingEmbedder`.         |
| `vector_store.py` | In-memory cosine search + `.npy`/JSON persistence.        |
| `ingest.py`       | documents → chunks → vectors → index.                     |
| `retriever.py`    | query → top-k cited chunks.                               |
| `tools.py`        | Provider-agnostic `ToolSpec`/`ToolRegistry` + RAG tool.   |
| `mcp_client.py`   | Sync bridge exposing MCP server tools to the agent.       |
| `llm.py`          | `LLMClient` protocol + Anthropic implementation.          |
| `agent.py`        | The tool-use loop.                                        |
| `cli.py`          | `ingest` / `retrieve` / `ask` / `eval`.                   |

---

## 🚀 Quickstart

```bash
git clone https://github.com/santosxxdev/agentic-rag-assistant.git
cd agentic-rag-assistant
python -m venv .venv && . .venv/Scripts/activate   # (Linux/macOS: source .venv/bin/activate)
pip install -r requirements-dev.txt
```

### 1. Build the index (no key needed)
```bash
python -m agentic_rag.cli ingest
```

### 2. Inspect retrieval (no key needed)
```bash
python -m agentic_rag.cli retrieve "how does bloc manage state" -k 3
```

### 3. Run the evals (no key needed)
```bash
python evals/run_evals.py
```

### 4. Ask the agent (needs a key)
```bash
cp .env.example .env        # then put your ANTHROPIC_API_KEY in it
python -m agentic_rag.cli ask "What is the if-null operator in Dart, and when do I use late?"
```

### 5. (Optional) Give the agent MCP tools
Point it at any MCP server — e.g. the companion Flutter DevTools server:
```bash
export MCP_SERVER_CMD=node
export MCP_SERVER_ARGS=../flutter-devtools-mcp/dist/index.js
python -m agentic_rag.cli ask "Generate a Dart model named Product with id:int and price:double"
```
The agent will discover the server's tools via `tools/list` and call them.

---

## 📊 Evaluation

`python evals/run_evals.py` builds a fresh index and scores retrieval against
`evals/dataset.jsonl`:

```
## Retrieval (8 questions, k=4)
Mean Recall@4: 0.875  |  Precision@4: 0.375  |  MRR: 0.875
Result: PASS (threshold Recall@4 >= 0.80)
```

> The suite is honest about limitations: with the lightweight offline hashing
> embedder, one lexically-sparse question is missed (Recall 0.875, not 1.0).
> That's the point of an eval — it **measures** the system rather than asserting
> it is perfect. A semantic embedder would be expected to close the gap.

Add `--judge` (with a key) to also generate grounded answers and score keyword
faithfulness against expected facts.

---

## 🧪 Tests

```bash
pytest
```
26 unit tests cover embeddings, chunking, the vector store (incl. persistence
round-trip), retrieval over the sample corpus, the eval metrics, and the agent
loop (driven by a scripted fake LLM — no network).

---

## 🛠️ Tech Stack

- **Python 3.10+**, `numpy`
- **anthropic** — LLM generation
- **mcp** — Model Context Protocol client
- **pytest** — tests
- Deterministic hashing embedder (no model download) with a pluggable
  `Embedder` interface for semantic/API embeddings.

---

## 👤 Author

**Mohamed Abdelfattah Ali** — Flutter & AI-focused Developer
GitHub: [@santosxxdev](https://github.com/santosxxdev)

## 📄 License

MIT — see [LICENSE](LICENSE).
