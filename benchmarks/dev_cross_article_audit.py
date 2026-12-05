"""Validate dev evidence and enumerate whole articles naming both ends of a chain."""
import argparse
import re
from pathlib import Path

from benchmarks.audit_shortcuts import normalized
from warhammer.core import Chunk, DATA, ROOT, file_hash, read_jsonl, write_json
from warhammer.datasets import Example, verify_against_corpus


def audit(dataset):
    examples = list(read_jsonl(dataset, Example))
    if len({e.id for e in examples}) != 5 or len(examples) != 5:
        raise ValueError("Expected five unique questions")
    chunks_path = DATA / "processed/chunks.jsonl"
    docs_path = DATA / "processed/documents.jsonl"
    corpus_hash = file_hash(chunks_path)
    gold_ids = {key for e in examples for key in e.gold_chunk_ids}
    chunks = {c.chunk_id: c for c in read_jsonl(chunks_path, Chunk) if c.chunk_id in gold_ids}
    rows = {}
    patterns = {}
    for item in examples:
        if (item.split != "dev" or item.dataset != "multihopqa" or len(item.gold_doc_ids) != 2
                or item.provenance["corpus_sha256"] != corpus_hash):
            raise ValueError(f"Unexpected dev item {item.id}")
        verify_against_corpus(item, chunks)
        rows[item.id] = {"start_documents": [], "answer_document_count": 0, "candidates": [], "evidence": []}
        patterns[item.id] = [re.compile(p) for p in item.provenance["shortcut_patterns"]]
    count = 0
    for doc in read_jsonl(docs_path):
        count += 1
        body = normalized(" ".join([doc["title"], *doc["metadata"].get("duplicate_titles", []), doc["text"]]))
        for item in examples:
            row = rows[item.id]
            left, right = patterns[item.id]
            start, end = left.search(body), right.search(body)
            if start:
                row["start_documents"].append(doc["title"])
            if end:
                row["answer_document_count"] += 1
            if start and end:
                row["candidates"].append({"doc_id": doc["doc_id"], "title": doc["title"],
                                          "start_mention": start[0], "answer_mention": end[0]})
            for evidence, endpoint in zip(item.evidence, (start, end), strict=True):
                chunk = chunks[evidence.chunk_id]
                if doc["doc_id"] != chunk.doc_id:
                    continue
                if endpoint is None:
                    raise ValueError(f"Endpoint pattern misses its gold article for {item.id}")
                offset = chunk.char_start + chunk.text.index(evidence.quote)
                stop = offset + len(evidence.quote)
                if doc["text"][offset:stop] != evidence.quote:
                    raise ValueError(f"Source span changed for {item.id}")
                row["evidence"].append({"doc_id": chunk.doc_id, "title": chunk.title, "chunk_id": chunk.chunk_id,
                                        "start": offset, "end": stop})
    for row in rows.values():
        if len(row["evidence"]) != 2 or not row["start_documents"] or not row["answer_document_count"]:
            raise ValueError("The scan must locate both gold sources and both endpoint patterns")
    return {"split": "dev", "documents": count, "documents_sha256": file_hash(docs_path),
            "chunks_sha256": corpus_hash, "questions_sha256": file_hash(dataset), "items": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "benchmarks/dev-cross-article/dev.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, audit(args.dataset))
