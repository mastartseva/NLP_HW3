"""Measure CPU FRIDA reranking of candidates from a frozen full-index dev search."""
import argparse
import json
from pathlib import Path
from statistics import mean
import time

from warhammer.core import Chunk, DATA, ROOT, file_hash, read_jsonl, settings, write_json
from warhammer.datasets import Example
from warhammer.metrics import retrieval_metrics
from warhammer.retrieval import Frida

DEPTHS = (5, 10, 15)


def compare(first_stage, examples, by_id, document_vectors, query_vectors):
    groups = {}
    for example, query_vector in zip(examples, query_vectors, strict=True):
        retrieved = first_stage[example.id]
        for depth in DEPTHS:
            pool = retrieved[:depth]
            scored = [(chunk_id, float(document_vectors[chunk_id] @ query_vector)) for chunk_id in pool]
            reranked = sorted(scored, key=lambda pair: -pair[1])
            for method, ranked in (("hybrid", pool), ("hybrid_then_frida", [key for key, _ in reranked])):
                metrics = {}
                for level in ("doc", "chunk"):
                    ranked_ids = ranked if level == "chunk" else [by_id[key].doc_id for key in ranked]
                    measures = retrieval_metrics(ranked_ids, getattr(example, f"gold_{level}_ids"), ks=(1, 3, 5))
                    metrics.update({f"{level}_{key}": value for key, value in measures.items()})
                group = groups.setdefault(f"{method}@{depth}", {"rows": []})
                group["rows"].append({"id": example.id, "ranked": ranked, "metrics": metrics})
    for group in groups.values():
        rows = group["rows"]
        group["summary"] = {key: mean(row["metrics"][key] for row in rows) for key in rows[0]["metrics"]}
    return groups


def run(source, dataset, chunks, batch_size):
    baseline = json.loads(source.read_text())
    meta = json.loads((dataset / "manifest.json").read_text())
    path = dataset / "retrievalqa/dev.jsonl"
    if (baseline["split"] != "dev" or not baseline["checkpoint"]["complete"]
            or meta["version"] != baseline["dataset_version"] or meta["corpus_sha256"] != file_hash(chunks)
            or baseline["corpus_sha256"] != meta["corpus_sha256"] or baseline["dev_sha256"] != file_hash(path)):
        raise ValueError("Candidate report and dev corpus differ")
    examples = list(read_jsonl(path, Example))
    selected = [row for row in baseline["observations"] if row["retriever"] == "hybrid"]
    first_stage = {row["query_id"]: [p["chunk_id"] for p in row["top_results"]] for row in selected}
    if (len(examples) != len(selected) or {e.id for e in examples} != first_stage.keys()
            or any(e.split != "dev" or e.dataset != "retrievalqa" for e in examples)
            or any(len(set(ids[:max(DEPTHS)])) != max(DEPTHS) for ids in first_stage.values())):
        raise ValueError("Incomplete or repeated dev candidates")
    ids = list(dict.fromkeys(key for pool in first_stage.values() for key in pool[:max(DEPTHS)]))
    needed = set(ids)
    by_id = {c.chunk_id: c for c in read_jsonl(chunks, Chunk) if c.chunk_id in needed}
    if by_id.keys() != needed:
        raise ValueError("Unknown candidate IDs")
    cfg = settings().embedding.model_copy(update={"device": "cpu", "batch_size": batch_size})
    encoder = Frida(cfg)
    started = time.monotonic()
    query_vectors = encoder.encode([e.question for e in examples], "search_query")
    doc_vectors = {}
    for i in range(0, len(ids), batch_size):
        batch = ids[i:i + batch_size]
        vectors = encoder.encode([by_id[key].passage() for key in batch], "search_document")
        doc_vectors.update(zip(batch, vectors, strict=True))
        print(f"Encoded {len(doc_vectors)} / {len(ids)} passages", flush=True)
    report = compare(first_stage, examples, by_id, doc_vectors, query_vectors)
    return {"schema": "frida-candidates-v1", "split": "dev", "first_stage": baseline["embedding"],
            "first_stage_points": baseline["checkpoint"]["processed"], "corpus_sha256": meta["corpus_sha256"],
            "dataset_version": meta["version"], "dev_sha256": file_hash(path), "source_sha256": file_hash(source),
            "reranker": cfg.model_dump(), "dtype": "float32", "questions": len(examples),
            "candidate_depths": DEPTHS, "distinct_passages": len(ids),
            "encoding_and_scoring_seconds": time.monotonic() - started, "groups": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=ROOT / "benchmarks/reviewed-v2")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    write_json(args.out, run(args.source, args.dataset, DATA / "processed/chunks.jsonl", args.batch_size))
