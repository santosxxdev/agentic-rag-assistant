"""Run the evaluation suite.

Two layers:
  * **Retrieval eval** (always, offline, no key): measures whether the RAG
    retriever surfaces the right source documents — Recall@k, Precision@k, MRR.
  * **Answer eval** (``--judge``, needs an API key): generates a grounded answer
    per question and scores keyword faithfulness against the expected facts.

Exits non-zero if mean Recall@k falls below ``MIN_RECALL`` so it can gate CI.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Make both the project root (for `evals`) and src (for `agentic_rag`) importable
# whether this is run as `python evals/run_evals.py` or via the CLI.
for _p in (str(_PROJECT_ROOT), str(_PROJECT_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agentic_rag.config import Config  # noqa: E402
from agentic_rag.embeddings import get_embedder  # noqa: E402
from agentic_rag.ingest import build_index  # noqa: E402
from agentic_rag.retriever import Retriever  # noqa: E402
from evals import metrics  # noqa: E402

DATASET = Path(__file__).resolve().parent / "dataset.jsonl"
TOP_K = 4
MIN_RECALL = 0.8


def load_dataset(path: Path = DATASET) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def run_retrieval_eval(cfg: Config, examples: list[dict]) -> dict:
    store = build_index(cfg.knowledge_dir, embedder=get_embedder(cfg.embedder))
    retriever = Retriever(store, get_embedder(cfg.embedder))

    recalls, precisions, rrs = [], [], []
    rows = []
    for ex in examples:
        chunks = retriever.retrieve(ex["question"], k=TOP_K)
        sources = [c.source for c in chunks]
        expected = ex["expected_sources"]
        r = metrics.recall_at_k(expected, sources, TOP_K)
        p = metrics.precision_at_k(expected, sources, TOP_K)
        rr = metrics.reciprocal_rank(expected, sources)
        recalls.append(r)
        precisions.append(p)
        rrs.append(rr)
        rows.append((ex["question"], r, p, rr, sources[0] if sources else "—"))

    return {
        "rows": rows,
        "recall": metrics.mean(recalls),
        "precision": metrics.mean(precisions),
        "mrr": metrics.mean(rrs),
    }


def run_answer_eval(cfg: Config, examples: list[dict]) -> dict:
    """Generate grounded answers and score keyword faithfulness (needs a key)."""
    from agentic_rag.llm import AnthropicLLM

    store = build_index(cfg.knowledge_dir, embedder=get_embedder(cfg.embedder))
    retriever = Retriever(store, get_embedder(cfg.embedder))
    llm = AnthropicLLM(cfg.api_key, cfg.model)

    scores = []
    for ex in examples:
        context = Retriever.format_context(retriever.retrieve(ex["question"], k=TOP_K))
        prompt = (
            f"Answer the question using ONLY this context.\n\n{context}\n\n"
            f"Question: {ex['question']}"
        )
        resp = llm.create(
            system="Answer concisely and only from the provided context.",
            messages=[{"role": "user", "content": prompt}],
            tools=[],
            max_tokens=300,
        )
        answer = "\n".join(
            b.text for b in resp.content if getattr(b, "type", None) == "text"
        )
        scores.append(metrics.keyword_faithfulness(answer, ex["expected_keywords"]))

    return {"faithfulness": metrics.mean(scores)}


def main(judge: bool = False) -> int:
    cfg = Config()
    examples = load_dataset()

    print(f"# RAG Evaluation ({len(examples)} questions, k={TOP_K})\n")
    ret = run_retrieval_eval(cfg, examples)

    print("## Retrieval")
    print("| # | Recall@k | Precision@k | RR | top source |")
    print("|---|----------|-------------|----|------------|")
    for i, (_, r, p, rr, src) in enumerate(ret["rows"], start=1):
        print(f"| {i} | {r:.2f} | {p:.2f} | {rr:.2f} | {src} |")
    print(
        f"\n**Mean Recall@{TOP_K}: {ret['recall']:.3f}  |  "
        f"Precision@{TOP_K}: {ret['precision']:.3f}  |  MRR: {ret['mrr']:.3f}**"
    )

    if judge:
        if not cfg.has_api_key:
            print("\n(Skipping answer eval: no ANTHROPIC_API_KEY.)")
        else:
            print("\n## Answer faithfulness (LLM-generated)")
            ans = run_answer_eval(cfg, examples)
            print(f"**Mean keyword faithfulness: {ans['faithfulness']:.3f}**")

    passed = ret["recall"] >= MIN_RECALL
    print(f"\nResult: {'PASS' if passed else 'FAIL'} "
          f"(threshold Recall@{TOP_K} >= {MIN_RECALL})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main(judge="--judge" in sys.argv))
