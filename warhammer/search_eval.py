import json
import time
from collections import defaultdict

import numpy as np

from .core import Chunk, file_hash, read_jsonl
from .experiment import dataset_rows
from .metrics import retrieval_metrics
from .retrieval import BM25


def run_search_eval(dataset, chunks_file, split, limit, k, retriever=None):
    corpus_sha = file_hash(chunks_file)
    dataset_meta = json.loads((dataset / "manifest.json").read_text())
    if dataset_meta["corpus_sha256"] != corpus_sha:
        raise ValueError("Датасет относится к другой версии чанков")
    examples = [example for example in dataset_rows(dataset, split, limit) if example.dataset == "retrievalqa"]
    if not examples:
        raise ValueError("Нет вопросов RetrievalQA для указанного разбиения")
    bm25 = retriever.bm25 if retriever else BM25(list(read_jsonl(chunks_file, Chunk)))
    searches = {"bm25": bm25.search}
    if retriever:
        searches.update(dense=retriever.dense, hybrid=retriever.hybrid)
    observations = []
    for method, search in searches.items():
        for example in examples:
            started = time.perf_counter()
            hits = search(example.question, k)
            elapsed = time.perf_counter() - started
            ranked = [{"chunk_id": h.chunk.chunk_id, "doc_id": h.chunk.doc_id,
                       "title": h.chunk.title, "scores": h.scores} for h in hits]
            metrics = {}
            for level in ("doc", "chunk"):
                for key, value in retrieval_metrics([row[f"{level}_id"] for row in ranked],
                                                    getattr(example, f"gold_{level}_ids")).items():
                    metrics[f"{level}_{key}"] = value
            observations.append({"query_id": example.id, "question": example.question, "retriever": method,
                                 "gold_doc_ids": example.gold_doc_ids, "gold_chunk_ids": example.gold_chunk_ids,
                                 "latency_seconds": elapsed, "metrics": metrics,
                                 "top_results": ranked[:10]})
    summary = {}
    for method in searches:
        aggregates = defaultdict(list)
        for row in observations:
            if row["retriever"] == method:
                for key, score in row["metrics"].items():
                    aggregates[key].append(score)
                aggregates["latency_seconds"].append(row["latency_seconds"])
        summary[method] = {key: float(np.mean(values)) for key, values in aggregates.items()}
    return {"schema": "retrieval-eval-v1", "split": split, "dataset": "RetrievalQA", "depth": k,
            "dataset_version": dataset_meta["version"], "corpus_sha256": corpus_sha,
            "examples": len(examples), "summary": summary, "observations": observations}
