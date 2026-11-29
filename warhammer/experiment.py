import hashlib
import json
import logging
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np

from .assistants import OPTIONAL, REGISTRY, Assistant
from .core import ROOT, Response, canonical, file_hash, fingerprint, read_jsonl, write_json
from .datasets import Example, KINDS
from .llm import InvalidLLMOutput, LLMError, RetryLater, Usage
from .metrics import Judgment, judge, ratio, score

SUMMARY_FIELDS = {
    "factqa": "accuracy", "retrievalqa": "doc_mrr", "hallucinationqa": "hallucination_rate",
    "multihopqa": "point_f1", "numericqa": "numeric_em",
}


class Run:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(path) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS observations (
                run TEXT, assistant TEXT, example TEXT, payload TEXT,
                PRIMARY KEY (run, assistant, example)
            )""")

    def get(self, run, assistant, example):
        with sqlite3.connect(self.path) as db:
            row = db.execute("SELECT payload FROM observations WHERE run=? AND assistant=? AND example=?",
                             (run, assistant, example)).fetchone()
        return json.loads(row[0]) if row else {}

    def save(self, run, assistant, example, row):
        with sqlite3.connect(self.path) as db:
            db.execute("INSERT OR REPLACE INTO observations VALUES (?, ?, ?, ?)",
                       (run, assistant, example, canonical(row)))

    def rows(self, run):
        with sqlite3.connect(self.path) as db:
            rows = db.execute("SELECT payload FROM observations WHERE run=? ORDER BY assistant, example",
                              (run,)).fetchall()
        return [json.loads(row[0]) for row in rows]


def load_dataset_snapshot(path, corpus_sha):
    metadata = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or not {"corpus_sha256", "counts", "version"} <= metadata.keys():
        raise ValueError("Неверный формат манифеста датасета")
    if metadata["corpus_sha256"] != corpus_sha:
        raise ValueError("Датасет относится к другой версии чанков")
    rows = []
    counts = {kind: {} for kind in KINDS}
    doc_splits = {}
    ids = set()
    for kind in KINDS:
        for split in ("dev", "test"):
            partition = list(read_jsonl(path / kind / f"{split}.jsonl", Example))
            counts[kind][split] = len(partition)
            for item in partition:
                if item.dataset != kind or item.split != split:
                    raise ValueError(f"В {kind}/{split} найдены чужие записи")
                if item.id in ids:
                    raise ValueError(f"Повторный идентификатор вопроса {item.id}")
                ids.add(item.id)
                for doc in item.gold_doc_ids:
                    if doc_splits.setdefault(doc, split) != split:
                        raise ValueError("Есть пересечение исходных документов dev и test")
            rows.extend(partition)
    ordered = sorted(rows, key=lambda item: (item.dataset, item.split, item.id))
    if metadata["version"] != fingerprint([x.model_dump(mode="json") for x in ordered]):
        raise ValueError("Контрольная сумма набора примеров изменилась")
    if counts != metadata["counts"]:
        raise ValueError("Число примеров не совпадает с манифестом")
    return metadata, rows


def select_examples(rows, split, maximum, kinds=KINDS):
    selected = []
    for kind in kinds:
        partition = [item for item in rows if item.dataset == kind and item.split == split]
        selected.extend(partition[:maximum])
    if not selected:
        raise ValueError("В выбранной части датасета нет вопросов указанных типов")
    return selected


def manifest(cfg, examples, split, corpus_sha, indexes, llm, assistants, judge_mode, calibration):
    assets = sorted([ROOT / "requirements.txt", *ROOT.glob("prompts/*.txt"), *ROOT.glob("warhammer/*.py")])
    result = {"config": cfg.model_dump(mode="json"), "split": split, "examples": [x.id for x in examples],
              "dataset_sha256": fingerprint([x.model_dump(mode="json") for x in examples]),
              "corpus_sha256": corpus_sha, "index": indexes, "assistant_ids": assistants,
              "models": {key: spec.identity() for key, spec in llm.aliases.items()},
              "judge": judge_mode, "calibration_fraction": calibration,
              "assets": {str(path.relative_to(ROOT)): file_hash(path) for path in assets}}
    return {**result, "id": fingerprint(result)[:24]}


async def evaluate(llm, cfg, retrieval, store, metadata, examples):
    run_id = metadata["id"]
    blocked = set()
    for dataset in KINDS:
        for example in (item for item in examples if item.dataset == dataset):
            for name in metadata["assistant_ids"]:
                row = store.get(run_id, name, example.id)
                if row.get("status") == "complete":
                    continue
                row.update(assistant_id=name, dataset=dataset, example=example.id,
                           question=example.question, gold_answer=example.gold_answer, status="partial")
                stage = "answer"
                spec = (REGISTRY | OPTIONAL)[name]
                alias = spec.model
                try:
                    if "response" in row:
                        response = Response.model_validate(row["response"])
                    else:
                        if alias in blocked:
                            continue
                        response = await Assistant(name, llm, retrieval, cfg.retrieval).answer(example.question)
                        row["response"] = response.model_dump(mode="json")
                        store.save(run_id, name, example.id, row)
                    stage = "judge"
                    verdict = Judgment.model_validate(row["judge"]) if "judge" in row else None
                    if metadata["judge"] != "none" and verdict is None:
                        alias = cfg.benchmark.judge
                        if alias in blocked:
                            continue
                        usage = Usage()
                        verdict = await judge(llm, alias, example, response, usage)
                        row.update(judge=verdict.model_dump(mode="json"), judge_usage=vars(usage))
                        store.save(run_id, name, example.id, row)
                    stage = "alternate_judge"
                    seed = hashlib.sha256(f"{cfg.benchmark.seed}/{example.id}".encode()).digest()
                    calibration = int.from_bytes(seed[:8], "big") / 2**64 < metadata["calibration_fraction"]
                    if calibration and verdict and "alternate_judge" not in row:
                        alias = cfg.benchmark.alternate_judge
                        if alias in blocked:
                            continue
                        primary = llm.aliases[cfg.benchmark.judge]
                        alternate = llm.aliases[cfg.benchmark.alternate_judge]
                        if (primary.endpoint, primary.model) == (alternate.endpoint, alternate.model):
                            raise ValueError("Калибровочный судья совпадает с основным")
                        usage = Usage()
                        second = await judge(llm, alias, example, response, usage)
                        row.update(alternate_judge=second.model_dump(mode="json"), alternate_usage=vars(usage))
                    row.update(status="complete", metrics=score(example, response, verdict, spec.search is not None))
                    row.pop("error", None)
                except LLMError as exc:
                    row["error"] = {"stage": stage, "message": str(exc)}
                    if isinstance(exc, RetryLater):
                        if exc.retry_after is not None:
                            row["error"]["retry_after_seconds"] = exc.retry_after
                        blocked.add(alias)
                        logging.warning("%s; %s пока пропущен, остальные маршруты продолжают работу", exc, alias)
                    store.save(run_id, name, example.id, row)
                    if not isinstance(exc, (InvalidLLMOutput, RetryLater)):
                        raise
                    continue
                store.save(run_id, name, example.id, row)


def report(rows, metadata, out: Path):
    import pandas as pd

    groups = defaultdict(list)
    for row in rows:
        groups[row["assistant_id"], row["dataset"]].append(row)
    summary = []
    tested = defaultdict(set)
    for row in rows:
        tested[row["dataset"]].add(row["example"])
    expected = metadata.get("example_counts", {})
    for name in metadata["assistant_ids"]:
        for dataset in KINDS:
            if expected and dataset not in expected:
                continue
            entries = groups[name, dataset]
            completed = [r for r in entries if r["status"] == "complete"]
            responses = [r["response"] for r in entries if "response" in r]
            metrics = defaultdict(list)
            for row in completed:
                for key, value in row["metrics"].items():
                    metrics[key].append(value)

            counts = {key: len(values) for key, values in metrics.items()}
            averages = {key: float(np.mean(values)) for key, values in metrics.items()
                        if not key.startswith("abstention_")}
            if dataset == "hallucinationqa" and completed:
                tp, fp, fn = (sum(metrics[key]) for key in ("abstention_tp", "abstention_fp", "abstention_fn"))
                precision = ratio(tp, tp + fp)
                recall = ratio(tp, tp + fn)
                averages.update(abstention_precision=precision, abstention_recall=recall,
                                abstention_f1=ratio(2 * tp, 2 * tp + fp + fn))
            calibration = [r for r in completed if "alternate_judge" in r]
            latencies = [r["latency"] for r in responses]
            total = expected.get(dataset, len(tested[dataset]))
            summary.append({"assistant": name, "dataset": dataset, "mode": metadata["judge"], "expected": total,
                            "complete": len(completed), "answered": len(responses),
                            "pending": total - len(completed), "success_ratio": ratio(len(completed), total),
                            "errors": sum(bool(r.get("error")) for r in entries),
                            "latency_mean": float(np.mean(latencies)) if latencies else None,
                            "latency_median": float(np.median(latencies)) if latencies else None,
                            **{key: sum(r[key] for r in responses)
                               for key in ("calls", "cache_hits", "input_tokens", "output_tokens")},
                            **{f"judge_{key}": sum(row.get("judge_usage", {}).get(key, 0)
                                                   + row.get("alternate_usage", {}).get(key, 0)
                                                   for row in entries)
                               for key in ("calls", "cache_hits", "input_tokens", "output_tokens")},
                            "calibration_n": len(calibration),
                            "judge_agreement": ratio(sum(r["judge"]["correctness"] == r["alternate_judge"]["correctness"]
                                                         for r in calibration), len(calibration)),
                            "metric_counts": counts, **averages})
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "summary.json", summary)
    fields = [("FactQA Accuracy", "factqa", "accuracy"), ("Retrieval MRR (doc)", "retrievalqa", "doc_mrr"),
              ("Hallucination Rate", "hallucinationqa", "hallucination_rate"),
              ("MultiHop F1", "multihopqa", "point_f1"), ("MultiHop Exact Match", "multihopqa", "em"),
              ("MultiHop Joint Evidence Recall", "multihopqa", "joint_evidence_recall"),
              ("Numeric EM", "numericqa", "numeric_em")]
    wide = [{"assistant": name, **{label: next((r.get(metric) for r in summary
                                              if r["assistant"] == name and r["dataset"] == kind), None)
                                   for label, kind, metric in fields}}
            for name in metadata["assistant_ids"]]
    pd.DataFrame(wide).to_csv(out / "comparison.csv", index=False, na_rep="N/A")
    pd.DataFrame(summary).drop(columns="metric_counts").to_csv(out / "metrics.csv", index=False, na_rep="N/A")
    write_json(out / "errors.json", [
        {key: row[key] for key in ("assistant_id", "dataset", "example", "question", "gold_answer")}
        | {"answer": row.get("response", {}).get("answer"), "error": row.get("error"),
           "judge_explanation": row.get("judge", {}).get("explanation")}
        for row in rows if row.get("error") or row.get("judge", {}).get("correctness") == 0
        or row.get("metrics", {}).get("numeric_em") == 0
    ])
    return summary


def blind_reviews(out, per_group):
    info = json.loads((out / "manifest.json").read_text())
    store = Run(out / "observations.sqlite3")
    rows = [row for row in store.rows(info["id"]) if row.get("judge")]
    groups = defaultdict(list)
    for row in rows:
        groups[row["assistant_id"], row["dataset"]].append(row)
    result, lookup = [], {}
    for (assistant, dataset), group in sorted(groups.items()):
        ordered = sorted(group, key=lambda row: fingerprint([info["id"], row["example"]]))
        for row in ordered[:per_group]:
            review_id = fingerprint([info["id"], assistant, row["example"]])[:18]
            result.append({"review_id": review_id, "dataset": dataset, "question": row["question"],
                           "gold_answer": row["gold_answer"], "response": row["response"]["answer"],
                           "context": [hit["chunk"]["text"] for hit in row["response"]["context"]],
                           "human_correctness": None, "comment": ""})
            lookup[review_id] = {"assistant": assistant, "example": row["example"],
                                 "judge_correctness": row["judge"]["correctness"]}
    return sorted(result, key=lambda row: row["review_id"]), lookup


def human_agreement(out, labels, per_group):
    _, lookup = blind_reviews(out, per_group)
    grouped = defaultdict(list)
    reviewed = set()
    disagreements = []
    for row in read_jsonl(labels):
        value = row["human_correctness"]
        if value is None:
            continue
        review_id = row["review_id"]
        if type(value) is not int or value not in {0, 1} or review_id not in lookup or review_id in reviewed:
            raise ValueError(f"Неверная или повторная ручная оценка {review_id}")
        reviewed.add(review_id)
        original = lookup[review_id]
        match = value == original["judge_correctness"]
        grouped[original["assistant"]].append(match)
        if not match:
            disagreements.append({**original, "review_id": review_id, "human_correctness": value,
                                  "comment": row.get("comment", "")})
    return {"n": len(reviewed), "agreement": ratio(sum(map(sum, grouped.values())), len(reviewed)),
            "by_assistant": {model: {"n": len(matches), "agreement": ratio(sum(matches), len(matches))}
                             for model, matches in sorted(grouped.items())}, "disagreements": disagreements}
