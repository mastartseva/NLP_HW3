"""Check published dev metrics directly from ranks, primary texts and saved answers."""
import argparse
import hashlib
import json
import math
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import mean

from warhammer.core import DATA, ROOT

# Pairs of excerpts independently identified in the same article for each dev answer.
WITNESSES = {
    "Земля": ("Терра",
              "Палата Астрономикона, где десять тысяч псайкеров поддерживают маяк ценой своих жизненных сил.",
              "известная в древности, как **Земля**"),
    "Асахейм": ("Фенрис", "Именно на этот мир приземлилась капсула с примархом Леманом Руссом.",
                "единственного континента планеты, известного на местном диалекте под именем «Асахейм», "
                "являются домом для огромного числа высших хищников — от адаптировавшихся к холоду мегазаурид"),
    "Скала": ("Тёмные Ангелы", "Капсулу одного из примархов, который позже станет известен как Лион Эль’Джонсон, "
              "выбросило на изолированную планету к северу от Ока Ужаса — мир смерти, известный как Калибан.",
              "в таинственной крепости на астероиде под названием Скала."),
    "Прометей": ("Саламандры", "Младенец Вулкан, подобно пылающей комете, упал среди закаленных и выносливых людей Ноктюрна",
                 "система Ноктюрн (Ноктюрн Прим, крепость легиона на луне Прометей)"),
    "Imperial Fists": ("Имперские Кулаки", "их примарха, могучего Рогала Дорна",
                      "**Имперские Кулаки** (англ. **Imperial Fists**)"),
}


def jsonl(path):
    with path.open() as stream:
        yield from (json.loads(line) for line in stream if line.strip())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def rank_metrics(ids, gold, ks):
    ordered = list(dict.fromkeys(ids))
    positions = [i for i, item in enumerate(ordered, start=1) if item in gold]
    result = {"mrr": 1 / positions[0] if positions else 0.0}
    for k in ks:
        hits = [p for p in positions if p <= k]
        discount = sum(1 / math.log2(p + 1) for p in hits)
        ideal = sum(1 / math.log2(p + 1) for p in range(1, min(k, len(gold)) + 1))
        result.update({f"recall@{k}": len(hits) / len(gold), f"precision@{k}": len(hits) / k,
                       f"ndcg@{k}": discount / ideal})
    return result


def verify_scores(rows, examples, documents, summary, ks):
    checks = []
    for identity, ids, published in rows:
        question = examples[identity]
        check(len(ids) == len(set(ids)), f"Duplicate ranked fragment in {identity}")
        scores = {}
        for level, ranking in (("chunk", ids), ("doc", [documents[i] for i in ids])):
            gold = set(question[f"gold_{level}_ids"])
            scores.update({f"{level}_{k}": v for k, v in rank_metrics(ranking, gold, ks).items()})
        check(scores.keys() == published.keys(), f"Unexpected metrics in {identity}")
        check(all(math.isclose(v, published[k], abs_tol=1e-12) for k, v in scores.items()), f"Scores differ for {identity}")
        checks.append(scores)
    check(len(rows) == len(examples) and {key for key, _, _ in rows} == examples.keys(), "Dev coverage differs")
    for key in checks[0]:
        check(math.isclose(mean(s[key] for s in checks), summary[key], abs_tol=1e-12), f"Mean differs for {key}")
    return len(checks)


def normalize_answer(s):
    return re.findall(r"[^\W_]+", s.casefold().replace("ё", "е"))


def verify_answer_metrics(outputs, questions):
    result = {}
    for filename in ("reviewed-v2-dev-local.json", "reviewed-v2-dev-small.json", "reviewed-v2-agentic-dev.json"):
        run = json.loads((outputs / filename).read_text())
        counts = Counter()
        unique = {}
        for row in run["rows"]:
            q = questions[row["id"]]
            check(q["split"] == "dev" and row["dataset"] == q["dataset"], "Unexpected dev answer")
            unique.setdefault(q["dataset"], set()).add(q["id"])
            counts["attempts"] += 1
            if row["status"] != "ok":
                counts["technical_errors"] += 1
                continue
            counts["answers"] += 1
            scores = row["metrics"]
            if "token_f1" in scores:
                answer = normalize_answer(row["answer"])
                refs = [normalize_answer(ref) for ref in [q["gold_answer"], *q["aliases"]]]
                observed = Counter(answer)
                f1 = max(2 * sum((observed & Counter(ref)).values()) / (len(answer) + len(ref))
                         for ref in refs)
                check(math.isclose(f1, scores["token_f1"]) and int(answer in refs) == scores["em"], "Answer score mismatch")
                counts["em_and_token_f1"] += 1
            if q["dataset"] == "numericqa":
                # Every saved numeric response is a standalone integer. Read it independently of the scorer.
                number = None if row["abstained"] else Decimal(row["answer"].strip())
                error = None if number is None else abs(number - Decimal(str(q["gold_number"])))
                check(scores["numeric_em"] == (error is not None and error <= Decimal(str(q["tolerance"])))
                      and scores["numeric_extraction"] == (number is not None), "Numeric score mismatch")
                check(scores.get("mae") == error, "Numeric absolute error mismatch")
                counts["numeric_answers"] += 1
            if q["dataset"] == "hallucinationqa":
                if q["provenance"]["expected_behavior"] == "correct":
                    check("abstention_tp" not in scores, "Correction treated as binary abstention")
                    continue
                expected, actual = q["should_abstain"], row["abstained"]
                observed = tuple(scores["abstention_" + key] for key in ("tp", "fp", "fn"))
                check(observed == (expected and actual, not expected and actual, expected and not actual),
                      "Abstention confusion matrix mismatch")
                counts["binary_abstentions_checked"] += 1
        result[filename] = {"counts": dict(counts), "unique_questions": {k: len(v) for k, v in unique.items()}}
    return result


def audit(fresh_search):
    data = ROOT / "benchmarks/reviewed-v2"
    outputs = ROOT / "results"
    questions = {q["id"]: q for path in sorted(data.glob("*/dev.jsonl")) for q in jsonl(path)}
    retrieval = {k: q for k, q in questions.items() if q["dataset"] == "retrievalqa"}
    multi = {k: q for k, q in questions.items() if q["dataset"] == "multihopqa"}
    search_path = outputs / "full-index-e5-dev.json"
    published = json.loads(search_path.read_text())
    frida = json.loads((outputs / "frida-candidates-dev.json").read_text())
    corpus = DATA / "processed"
    check(digest(corpus / "chunks.jsonl") == published["corpus_sha256"] == frida["corpus_sha256"], "Corpus mismatch")
    check(digest(data / "retrievalqa/dev.jsonl") == published["dev_sha256"] == frida["dev_sha256"], "Dev mismatch")
    check(digest(search_path) == frida["source_sha256"], "FRIDA used a different candidate search")
    search_rows = published["observations"]
    if fresh_search:
        fresh_run = json.loads(fresh_search.read_text())
        fresh_ranks = {(r["retriever"], r["query_id"]): r["top_results"] for r in fresh_run["observations"]}
        check(len(fresh_ranks) == len(search_rows), "Fresh search has different coverage")
        for row in search_rows:
            saved = row["top_results"]
            fresh = fresh_ranks[row["retriever"], row["query_id"]]
            check([p["chunk_id"] for p in fresh] == [p["chunk_id"] for p in saved], "Fresh search order changed")
    docs_by_chunk = {}
    proof_chunks = {}
    required = {e["chunk_id"] for q in multi.values() for e in q["evidence"]}
    for c in jsonl(corpus / "chunks.jsonl"):
        docs_by_chunk[c["chunk_id"]] = c["doc_id"]
        if c["chunk_id"] in required:
            proof_chunks[c["chunk_id"]] = c["text"]
    groups = {}
    for method, summary in published["summary"].items():
        rows = [(r["query_id"], [c["chunk_id"] for c in r["top_results"]], r["metrics"])
                for r in search_rows if r["retriever"] == method]
        groups[method] = verify_scores(rows, retrieval, docs_by_chunk, summary, (1, 3, 5, 10))
    hybrid = {r["query_id"]: [c["chunk_id"] for c in r["top_results"]] for r in search_rows if r["retriever"] == "hybrid"}
    for name, group in frida["groups"].items():
        method, depth = name.split("@")
        rows = [(r["id"], r["ranked"], r["metrics"]) for r in group["rows"]]
        for identity, ids, _ in rows:
            pool = hybrid[identity][:int(depth)]
            check(len(ids) == len(pool) and set(ids) == set(pool), "Unequal FRIDA candidate pools")
            if method == "hybrid":
                check(ids == pool, "Baseline reordered")
        groups[name] = verify_scores(rows, retrieval, docs_by_chunk, group["summary"], (1, 3, 5))
    titles = {item[0] for item in WITNESSES.values()}
    witnesses = {d["title"]: d for d in jsonl(corpus / "documents.jsonl") if d["title"] in titles}
    pairs = []
    for q in multi.values():
        title, *quotes = WITNESSES[q["gold_answer"]]
        doc = witnesses[title]
        spans = []
        for quote in quotes:
            start = doc["text"].index(quote)
            spans.append({"start": start, "end": start + len(quote), "quote": quote})
        pairs.append({"question_id": q["id"], "answer": q["gold_answer"], "article": title, "doc_id": doc["doc_id"], "spans": spans})

    exact = {}
    joint = 0
    for phase, filename in (("before", "reviewed-v2-dev-local.json"), ("after", "reviewed-v2-agentic-dev.json")):
        rows = [r for r in json.loads((outputs / filename).read_text())["rows"] if r["config"] == "hops3" and r["id"] in multi]
        check(len(rows) == len(multi) and {r["id"] for r in rows} == multi.keys(), "Unpaired MultiHop rows")
        total = 0
        for r in rows:
            q = multi[r["id"]]
            correct = normalize_answer(r["answer"]) in [normalize_answer(ref) for ref in [q["gold_answer"], *q["aliases"]]]
            check(r["metrics"]["em"] == int(correct), "Saved EM differs")
            total += correct
            if phase == "after":
                ranges = r["diagnostics"]["context_ranges"]
                hits = []
                for ev in q["evidence"]:
                    key = ev["chunk_id"]
                    view = slice(*ranges[key]) if key in ranges else slice(0, 0)
                    hits.append(key in r["context_ids"] and ev["quote"] in proof_chunks[key][view])
                check(r["metrics"]["joint_evidence_recall"] == int(all(hits)), "Saved joint evidence differs")
                joint += all(hits)
        exact[phase] = total
    return {"split": "dev", "corpus_sha256": published["corpus_sha256"], "documents_sha256": digest(corpus / "documents.jsonl"),
            "fresh_search_orders_compared": len(search_rows) if fresh_search else 0, "rows_recomputed": groups,
            "answer_metric_checks": verify_answer_metrics(outputs, questions),
            "multihop_exact": exact, "multihop_joint_evidence_after": joint, "one_article_witnesses": pairs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh-search", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.fresh_search), ensure_ascii=False, indent=2))
