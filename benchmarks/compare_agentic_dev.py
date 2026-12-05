"""Build matched before/after measures from two saved local dev runs."""
import argparse
import json
from pathlib import Path
from statistics import median

from warhammer.core import fingerprint, write_json

GROUPS = {"hops3": "multihopqa", "corrective": "hallucinationqa", "corrective-no-retry": "hallucinationqa",
          "hops1": "multihopqa", "hops2": "multihopqa", "hops3-small": "multihopqa"}
FIXED = ("dataset_version", "split", "corpus_sha256", "model", "weights_sha256", "server_build", "context_tokens",
         "slots", "seed", "temperature", "index", "embedding", "retrieval_defaults", "overrides", "prompt_response_cache")


def observations(run, config):
    dataset = GROUPS[config]
    rows = [r for r in run["rows"] if r["config"] == config and r["dataset"] == dataset]
    expected = run["manifest"]["design"][dataset]
    if len(rows) != 5 or len(set(expected)) != 5 or {r["id"] for r in rows} != set(expected):
        raise ValueError(f"Incomplete or duplicated observations for {config}")
    return {r["id"]: r for r in rows}


def measures(rows):
    valid = [r for r in rows if r["status"] == "ok"]
    measures = {
        "attempts": len(rows), "responses": len(valid), "errors": len(rows) - len(valid),
        "requests": sum(call["calls"] for r in rows for call in r["calls"]),
        "median_seconds": round(median(r["seconds"] for r in rows), 2),
        "second_searches": sum(len(r["queries"]) > 1 for r in valid),
        "abstentions": sum(r["abstained"] for r in valid),
    }
    for name in ("em", "evidence_recall", "joint_evidence_recall", "abstention_tp", "abstention_fp", "abstention_fn"):
        values = [r["metrics"][name] for r in valid if name in r["metrics"]]
        if values:
            measures[name] = round(sum(values) / len(values), 4) if name == "evidence_recall" else sum(values)
            measures[name + "_n"] = len(values)
    return measures


def compare(before, after):
    for run in (before, after):
        if run["run_id"] != fingerprint(run["manifest"]):
            raise ValueError("Run manifest checksum mismatch")
    if len(after["rows"]) != after["expected"] or after["expected"] != 5 * len(GROUPS):
        raise ValueError("Expected the complete agentic dev design")
    different = [key for key in FIXED if before["manifest"][key] != after["manifest"][key]]
    if different or before["manifest"]["split"] != "dev" or after["manifest"].get("comparisons") != "agentic-dev":
        raise ValueError(f"Runs do not describe the same dev experiment: {different}")
    result = {}
    for config in GROUPS:
        previous, current = observations(before, config), observations(after, config)
        if previous.keys() != current.keys():
            raise ValueError(f"Question IDs changed for {config}")
        paired = []
        for key, old in previous.items():
            new = current[key]
            pair = {"id": key}
            for label, row in (("before", old), ("after", new)):
                pair[label] = {field: row.get(field) for field in ("status", "answer", "abstained", "queries")}
                pair[label]["cited_ids"] = row.get("cited_ids", [])
            paired.append(pair)
        result[config] = {"before": measures(previous.values()), "after": measures(current.values()), "pairs": paired}
    return {"split": "dev", "before_run": before["run_id"], "after_run": after["run_id"], "groups": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    write_json(args.out, compare(json.loads(args.before.read_text()), json.loads(args.after.read_text())))
