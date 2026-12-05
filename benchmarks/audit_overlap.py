"""Compare held-out question wording against historical questions and other held-out items."""
import argparse
import json
from pathlib import Path

import numpy as np

from warhammer.core import ROOT, read_jsonl, settings, write_json
from warhammer.datasets import Example
from warhammer.e5 import E5, retrieval_settings
from warhammer.experiment import load_dataset_snapshot


def overlap(dataset, threshold):
    metadata = json.loads((dataset / "manifest.json").read_text())
    _, rows = load_dataset_snapshot(dataset, metadata["corpus_sha256"])
    history = {row.question for path in (ROOT / "benchmarks/pilot").glob("*/*.jsonl")
               for row in read_jsonl(path, Example)}
    history.update(row.question for row in read_jsonl(ROOT / "benchmarks/multihop-diagnostics.jsonl", Example))
    diagnostics = json.loads((ROOT / "results/multihop-world-check.json").read_text())
    history.update(row["question"] for row in diagnostics["new_local_search_checks"])
    history.update(row.question for row in rows if row.split == "dev")
    history = sorted(history)
    test = [row for row in rows if row.split == "test"]
    config = retrieval_settings(settings()).embedding
    encoder = E5(config)
    vectors = encoder.encode(history + [row.question for row in test], "paraphrase")
    held_out = vectors[len(history):]
    prior_scores = held_out @ vectors[:len(history)].T
    within_scores = held_out @ held_out.T
    pairs = np.triu_indices(len(test), k=1)
    history_i, history_j = np.unravel_index(prior_scores.argmax(), prior_scores.shape)
    best_pair = within_scores[pairs].argmax()
    return {
        "dataset_version": metadata["version"], "corpus_sha256": metadata["corpus_sha256"],
        "model": config.model, "revision": config.revision, "precision": "int8", "prefix": "query",
        "cosine_threshold": threshold, "historical_unique_questions": len(history),
        "new_test_questions": len(test), "history_pairs_checked": prior_scores.size,
        "max_cosine_to_history": float(prior_scores.max()),
        "nearest_historical_pair": {"question_id": test[history_i].id, "prior_question": history[history_j]},
        "history_review_pairs": [
            {"question_id": test[i].id, "prior_question": history[j], "cosine": float(prior_scores[i, j])}
            for i, j in zip(*np.where(prior_scores >= threshold))
        ],
        "within_test_pairs_checked": len(pairs[0]), "max_cosine_within_test": float(within_scores[pairs].max()),
        "nearest_within_test_pair": [test[pairs[0][best_pair]].id, test[pairs[1][best_pair]].id],
        "within_test_review_pairs": [
            {"question_id": test[i].id, "other_id": test[j].id, "cosine": float(within_scores[i, j])}
            for i, j in zip(*pairs) if within_scores[i, j] >= threshold
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "benchmarks/reviewed-v2")
    parser.add_argument("--threshold", type=float, default=.9)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, overlap(args.dataset, args.threshold))
