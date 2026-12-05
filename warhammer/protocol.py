"""Acceptance checks for the 25-dev / 50-test benchmark."""
import json
from collections import Counter

from .core import ROOT, read_jsonl
from .datasets import Example, KINDS, question_terms


def check_final_dataset(rows):
    expected = {(kind, split): count for kind in KINDS for split, count in (("dev", 5), ("test", 10))}
    observed = Counter((item.dataset, item.split) for item in rows)
    if observed != expected:
        raise ValueError("Итоговая выборка требует 5 dev и 10 test для каждого типа")
    test = [item for item in rows if item.split == "test"]
    balance = Counter(item.label for item in test if item.dataset == "hallucinationqa")
    if balance != {"answerable": 5, "false_premise": 2, "invented_entity": 1, "cross_universe": 1, "insufficient": 1}:
        raise ValueError("Нарушен баланс HallucinationQA")
    history = ROOT / "benchmarks"
    prior = [item for path in sorted((history / "pilot").glob("*/*.jsonl"))
             for item in read_jsonl(path, Example)]
    prior.extend(read_jsonl(history / "multihop-diagnostics.jsonl", Example))
    prior.extend(item for item in rows if item.split == "dev")
    used_docs = {doc for item in prior for doc in item.gold_doc_ids}
    used_questions = [question_terms(item.question)[1] for item in prior]
    diagnostics = json.loads((ROOT / "results/multihop-world-check.json").read_text())
    used_questions.extend(question_terms(row["question"])[1] for row in diagnostics["new_local_search_checks"])
    for item in test:
        grams = question_terms(item.question)[1]
        if used_docs.intersection(item.gold_doc_ids):
            raise ValueError(f"Источник {item.id} уже использовался в пилоте, dev или диагностике")
        if any(len(grams & other) / len(grams | other) >= .79 for other in used_questions):
            raise ValueError(f"В test повторяется ранее использованный вопрос: {item.id}")
        used_questions.append(grams)
