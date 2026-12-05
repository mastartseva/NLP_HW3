"""Recheck dev answer scores, citations and evidence spans from the stored pilot rows."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from warhammer.core import DATA, ROOT, Response, file_hash, read_jsonl
from warhammer.datasets import Example
from warhammer.metrics import score


def summarize(results):
    benchmark = ROOT / "benchmarks"
    paths = [benchmark / "reviewed-v2" / kind / "dev.jsonl" for kind in ("factqa", "numericqa")]
    paths += [benchmark / "dev-cross-article/dev.jsonl", benchmark / "dev-numeric-units.jsonl"]
    examples = {e.id: e for path in paths for e in read_jsonl(path, Example)}
    audit = json.loads((results / "dev-cross-article-audit.json").read_text())
    docs = DATA / "processed/documents.jsonl"
    if file_hash(docs) != audit["documents_sha256"]:
        raise ValueError("The evidence audit uses a different document snapshot")
    # Only the ten gold articles are needed to recheck visible and cited evidence.
    needed = {s["doc_id"] for row in audit["items"].values() for s in row["evidence"]}
    source = {d["doc_id"]: d["text"] for d in read_jsonl(docs) if d["doc_id"] in needed}
    groups = defaultdict(list)
    for name in ("dev-fact-numeric-full", "dev-cross-article-pilot", "dev-evidence-controls"):
        run = json.loads((results / f"{name}.json").read_text())
        if len(run["rows"]) != run["expected"]:
            raise ValueError(f"Incomplete run {name}")
        for row in run["rows"]:
            item = examples[row["id"]]
            group = groups[name, item.dataset, row["config"]]
            group.append(row)
            if row["status"] != "ok":
                continue
            response = Response(assistant_id=row["config"], question=item.question,
                                answer=row["answer"], abstained=row["abstained"])
            scores = score(item, response)
            for key, value in scores.items():
                if value != row["metrics"][key]:
                    raise ValueError(f"{name}/{item.id}: wrong {key}")
            if item.dataset == "multihopqa":
                passages = {s["chunk_id"]: source[s["doc_id"]][s["start"]:s["end"]] for s in row["context_spans"]
                            if s["doc_id"] in source}
                quotes = [e.quote for e in item.evidence]
                row["cited_both"] = all(any(q in passages.get(key, "") for key in row["cited_ids"]) for q in quotes)
                expected = all(e.quote in passages.get(e.chunk_id, "") for e in item.evidence)
                if row["metrics"]["joint_evidence_recall"] != expected:
                    raise ValueError(f"{name}/{item.id}: inconsistent evidence recall")
    result = []
    for (run, kind, config), rows in groups.items():
        valid = [r for r in rows if r["status"] == "ok"]
        metrics = [r["metrics"] for r in valid]
        key = "numeric_em" if kind == "numericqa" else "em"
        summary = dict(run=run, kind=kind, config=config, attempts=len(rows), answers=len(valid),
                       exact=sum(s[key] for s in metrics), median_seconds=round(median(r["seconds"] for r in rows), 2),
                       calls=sum(c["calls"] for r in rows for c in r["calls"]))
        if kind == "multihopqa":
            summary.update(joint=sum(s["joint_evidence_recall"] for s in metrics),
                           cited_both=sum(r["cited_both"] for r in valid),
                           evidence_recall=mean(s["evidence_recall"] for s in metrics) if valid else None)
        if kind == "numericqa":
            summary["extracted"] = sum(s["numeric_extraction"] for s in metrics)
            summary["unit_matches"] = sum(s["unit_accuracy"] for s in metrics if "unit_accuracy" in s)
            summary["unit_questions"] = sum(bool(examples[r["id"]].unit) for r in rows)
        if kind == "factqa":
            summary["mean_token_f1_on_answers"] = mean(s["token_f1"] for s in metrics) if valid else None
        result.append(summary)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    print(json.dumps(summarize(parser.parse_args().results), ensure_ascii=False, indent=2))
