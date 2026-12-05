"""Evaluate RetrievalQA dev and cross-check dense search against every stored vector."""
import argparse
import json
from contextlib import closing
from pathlib import Path

import numpy as np

from warhammer.core import DATA, ROOT, file_hash, read_jsonl, settings, write_json
from warhammer.datasets import Example
from warhammer.e5 import retrieval_settings
from warhammer.retrieval import COLLECTION, Retrieval
from warhammer.search_eval import evaluate_queries


def exact_checks(retrieval, examples, observed):
    ids, blocks, offset = [], [], None
    while True:
        points, offset = retrieval.client.scroll(COLLECTION, limit=128, offset=offset,
                                                 with_payload=False, with_vectors=True)
        ids.extend(point.id for point in points)
        blocks.append(np.asarray([point.vector for point in points], dtype=np.float32))
        if offset is None:
            break
    matrix = np.concatenate(blocks)
    rows = {row["query_id"]: row for row in observed if row["retriever"] == "dense"}
    positions = {chunk_id: pos for pos, chunk_id in enumerate(ids)}
    if len(positions) != len(retrieval.bm25.chunks):
        raise ValueError("Exact search and corpus sizes differ")
    checks = []
    for item in examples:
        vector, = retrieval.embedder.encode([item.question], "search_query")
        scores = matrix @ vector
        ranked = rows[item.id]["top_results"][:10]
        expected = np.sort(scores)[::-1][:len(ranked)]
        actual = np.array([scores[positions[hit["chunk_id"]]] for hit in ranked])
        reported = np.array([hit["scores"]["dense"] for hit in ranked])
        if (len(ranked) != min(10, len(ids)) or len({p["chunk_id"] for p in ranked}) != len(ranked)
                or not np.allclose(actual, expected, rtol=0, atol=1e-5)
                or not np.allclose(actual, reported, rtol=0, atol=1e-5)):
            raise ValueError(f"Exact cosine top-10 differs for {item.id}")
        checks.append({"id": item.id, "compared": len(scores), "top_k": len(ranked),
                       "max_score_error": float(max(abs(actual - reported)))})
    return checks


def run(dataset, chunks, index):
    meta = json.loads((dataset / "manifest.json").read_text())
    corpus = file_hash(chunks)
    if meta["corpus_sha256"] != corpus:
        raise ValueError("Benchmark corpus checksum differs")
    path = dataset / "retrievalqa/dev.jsonl"
    examples = list(read_jsonl(path, Example))
    if (len(examples) != meta["counts"]["retrievalqa"]["dev"] or not examples
            or len({item.id for item in examples}) != len(examples)
            or any(item.dataset != "retrievalqa" or item.split != "dev" for item in examples)):
        raise ValueError("Unexpected dev partition")
    cfg = retrieval_settings(settings())
    with closing(Retrieval(index, chunks, cfg.embedding, cfg.retrieval)) as retrieval:
        report = evaluate_queries(examples, chunks, "dev", cfg.retrieval.rank_depth, retrieval, meta["version"], corpus,
                                  saved_depth=cfg.retrieval.rank_depth)
        report.update(embedding=cfg.embedding.model_dump(), dev_sha256=file_hash(path),
                      checkpoint=json.loads((index / "checkpoint.json").read_text()),
                      exact_dense=exact_checks(retrieval, examples, report["observations"]))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "benchmarks/reviewed-v2")
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, run(args.dataset, DATA / "processed/chunks.jsonl", args.index))
