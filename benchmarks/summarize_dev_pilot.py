"""Summarize paired comparisons without scoring failed generations as answers."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

from benchmarks.local_dev_pilot import COMPARISONS, PILOT


def summarize(experiment, ratings=None):
    rows = experiment["rows"]
    model = experiment["manifest"].get("model", {}).get("model")
    designs = experiment["manifest"]["design"]
    baseline_only = experiment["manifest"].get("baseline_only", False)
    groups = {"pilot": ([ids[0] for ids in designs.values()], ("baseline",) if baseline_only else PILOT)}
    if not baseline_only:
        groups.update({kind: (designs[kind], names) for kind, names in COMPARISONS.items()})
    for group, (ids, names) in groups.items():
        for name in names:
            subset = [r for r in rows if r["id"] in ids and r["config"] == name]
            good = [r for r in subset if r["status"] == "ok"]
            result = {"model": model, "group": group, "config": name, "expected": len(ids), "attempted": len(subset), "ok": len(good),
                      "errors": len(subset) - len(good), "median_seconds_attempted": None, "requests": 0,
                      "input_tokens": 0, "output_tokens": 0}
            if subset:
                result["median_seconds_attempted"] = round(median(r["seconds"] for r in subset), 2)
            for row in subset:
                for call in row["calls"]:
                    result["requests"] += call["calls"]
                    result["input_tokens"] += call["input_tokens"]
                    result["output_tokens"] += call["output_tokens"]
            for metric in ("em", "token_f1", "numeric_em", "doc_recall@5", "doc_mrr", "chunk_recall@5",
                           "evidence_recall", "joint_evidence_recall"):
                values = [r["metrics"][metric] for r in good if metric in r["metrics"]]
                if group == "pilot" and metric in ("doc_recall@5", "doc_mrr", "chunk_recall@5"):
                    values = [r["metrics"][metric] for r in good if r["dataset"] == "retrievalqa"
                              and metric in r["metrics"]]
                result[metric] = round(mean(values), 4) if values else None
                result[metric + "_n"] = len(values)
            if ratings is not None:
                verdicts = [ratings[model, name, row["id"]] for row in good]
                result["editorial_correct"] = sum(verdicts)
                result["editorial_n"] = len(verdicts)
            for key in ("abstention_tp", "abstention_fp", "abstention_fn"):
                values = [row["metrics"][key] for row in good if key in row["metrics"]]
                result[key] = sum(values) if values else None
            result["abstained"] = sum(r["abstained"] for r in good)
            result["repeated_searches"] = sum(len(r["queries"]) > 1 for r in good)
            yield result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--additional-run", type=Path, action="append", default=[])
    parser.add_argument("--answer-review", type=Path, help="Optional editorial verdicts keyed by model, configuration and question")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ratings = None
    if args.answer_review:
        reviews = json.loads(args.answer_review.read_text())["rows"]
        ratings = {(r["model"], r["config"], r["id"]): r["correct"] for r in reviews if r["status"] == "ok"}
    summaries = [row for path in [args.run, *args.additional_run]
                 for row in summarize(json.loads(path.read_text()), ratings)]
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=summaries[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)
