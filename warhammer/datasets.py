import hashlib
import random
import re
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, FiniteFloat, model_validator

from .core import Chunk, fingerprint, read_jsonl, write_json, write_jsonl
from .llm import InvalidLLMOutput, Usage, prompt
from .retrieval import terms

Kind = Literal["factqa", "retrievalqa", "hallucinationqa", "multihopqa", "numericqa"]
KINDS = ("factqa", "retrievalqa", "hallucinationqa", "multihopqa", "numericqa")
Label = Literal["answerable", "false_premise", "cross_universe", "invented_entity", "insufficient"]


class Evidence(BaseModel):
    chunk_id: str
    quote: str = Field(min_length=12, max_length=640)


class NumericOperation(BaseModel):
    operation: Literal["identity", "add", "subtract", "count"]
    operands: list[str] = Field(min_length=1, max_length=20)

    def calculate(self, quotes):
        if any(not any(re.search(rf"(?<!\w){re.escape(operand)}(?!\w)", quote, re.IGNORECASE)
                       for quote in quotes) for operand in self.operands):
            raise ValueError("Каждый операнд должен встречаться в подтверждающих цитатах")
        if self.operation == "count":
            if len({item.casefold() for item in self.operands}) != len(self.operands):
                raise ValueError("В подсчёте есть повторные элементы")
            return len(self.operands)
        values = [read_literal(operand) for operand in self.operands]
        if self.operation == "add":
            return sum(values)
        if self.operation == "subtract" and len(values) == 2:
            return values[0] - values[1]
        if self.operation == "identity" and len(values) == 1:
            return values[0]
        raise ValueError("Количество операндов не соответствует операции")


def read_literal(value):
    if re.fullmatch(r"-?\d+(?:[.,]\d+)?", value):
        return float(value.replace(",", "."))
    numerals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    roman = r"M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})"
    if not value or not re.fullmatch(roman, value):
        raise ValueError(f"Не распознано число «{value}»")
    digits = [numerals[ch] for ch in value]
    return sum(-digit if digit < next_digit else digit for digit, next_digit in zip(digits, digits[1:] + [0]))


class Draft(BaseModel):
    question: str = Field(min_length=12, max_length=420)
    gold_answer: str = Field(min_length=1, max_length=1000)
    aliases: list[str] = Field(default_factory=list, max_length=10)
    evidence: list[Evidence] = Field(default_factory=list, max_length=8)
    label: Label = "answerable"
    explanation: str = ""
    gold_points: list[str] = Field(default_factory=list, max_length=8)
    reasoning_steps: list[str] = Field(default_factory=list, max_length=8)
    hard_negative_doc_ids: list[str] = Field(default_factory=list)
    gold_number: FiniteFloat | None = None
    unit: str | None = None
    tolerance: FiniteFloat = Field(default=0, ge=0)
    gold_entities: list[str] = Field(default_factory=list)
    derivation: NumericOperation | None = None


def expected_behavior(label):
    return {"answerable": "answer", "false_premise": "correct"}.get(label, "abstain")


class Example(Draft):
    id: str
    dataset: Kind
    gold_doc_ids: list[str]
    gold_chunk_ids: list[str]
    should_abstain: bool
    provenance: dict
    split: Literal["dev", "test"] | None = None

    @model_validator(mode="after")
    def semantics(self):
        behavior = self.provenance.get("expected_behavior")
        if behavior is not None and behavior != expected_behavior(self.label):
            raise ValueError("Ожидаемое поведение не соответствует типу вопроса")
        if self.should_abstain != (behavior == "abstain" if behavior else self.label != "answerable"):
            raise ValueError("Несогласованный флаг отказа")
        if self.dataset != "hallucinationqa" and self.label != "answerable":
            raise ValueError("Неответимые вопросы допускаются только в HallucinationQA")
        if (self.label in {"answerable", "false_premise"} and not self.evidence
                or self.label != "answerable" and not self.explanation):
            raise ValueError("Нужны цитаты или объяснение отказа")
        if self.dataset == "multihopqa" and (
            len(self.gold_doc_ids) < 2 or len(self.gold_points) < 2 or len(self.reasoning_steps) < 2
        ):
            raise ValueError("MultiHopQA требует минимум два документа, шага и факта")
        if self.dataset == "numericqa" and self.gold_number is None:
            raise ValueError("NumericQA требует эталонное число")
        if len(set(self.gold_doc_ids)) != len(self.gold_doc_ids) or set(self.gold_chunk_ids) != {
            item.chunk_id for item in self.evidence
        }:
            raise ValueError("Неконсистентные идентификаторы доказательств")
        if set(self.hard_negative_doc_ids) & set(self.gold_doc_ids):
            raise ValueError("Релевантный документ попал в hard negatives")
        return self


class Review(BaseModel):
    accepted: bool
    unambiguous: bool
    evidence_correct: bool
    dataset_fit: bool
    needs_multiple_sources: bool = False
    reason: str = Field(min_length=1, max_length=1000)


def as_example(kind, candidate: Draft, pool: dict[str, Chunk], provenance, known_doc_ids=None):
    documents = set()
    for item in candidate.evidence:
        chunk = pool.get(item.chunk_id)
        if chunk is None or item.quote not in chunk.text:
            raise ValueError("Цитата дословно отсутствует в предоставленном чанке")
        documents.add(chunk.doc_id)
    known = known_doc_ids if known_doc_ids is not None else {chunk.doc_id for chunk in pool.values()}
    if set(candidate.hard_negative_doc_ids) - known:
        raise ValueError("Неизвестный идентификатор hard negative")
    payload = candidate.model_dump()
    if candidate.derivation:
        number = candidate.derivation.calculate([item.quote for item in candidate.evidence])
        if candidate.gold_number is not None and abs(number - candidate.gold_number) > 1e-9:
            raise ValueError("Эталон не совпадает с программным расчётом")
        payload["gold_number"] = number
    key = fingerprint([kind, terms(candidate.question)])
    return Example(**payload, id=f"{kind}-{key[:16]}", dataset=kind, gold_doc_ids=sorted(documents),
                   gold_chunk_ids=sorted({item.chunk_id for item in candidate.evidence}),
                   should_abstain=(provenance["expected_behavior"] == "abstain" if "expected_behavior" in provenance
                                   else candidate.label != "answerable"), provenance=provenance)


def verify_against_corpus(example, chunks):
    candidate = Draft.model_validate(example.model_dump())
    confirmed = as_example(example.dataset, candidate, chunks, example.provenance)
    if (example.id, example.gold_doc_ids, example.gold_chunk_ids) != (
        confirmed.id, confirmed.gold_doc_ids, confirmed.gold_chunk_ids
    ):
        raise ValueError(f"У {example.id} изменились эталоны или ссылки")


def question_terms(question):
    normalized = " ".join(terms(question))
    grams = {normalized[i:i + 3] for i in range(max(1, len(normalized) - 2))}
    return normalized, grams


def deduplicate(examples, threshold=.79):
    accepted, rejected, exact = [], [], set()
    postings = defaultdict(list)
    previous = []
    for item in examples:
        normalized, grams = question_terms(item.question)
        counts = defaultdict(int)
        for gram in grams:
            for index in postings[gram]:
                counts[index] += 1
        near = any(overlap / len(grams | previous[index]) >= threshold
                   for index, overlap in counts.items())
        if normalized in exact or near:
            rejected.append(item)
            continue
        exact.add(normalized)
        for gram in grams:
            postings[gram].append(len(previous))
        previous.append(grams)
        accepted.append(item)
    return accepted, rejected


def split_examples(examples, seed, test_fraction):
    parent = list(range(len(examples)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner = {}
    for index, item in enumerate(examples):
        for doc_id in item.gold_doc_ids:
            parent[root(index)] = root(owner.setdefault(doc_id, index))
    groups = defaultdict(list)
    for index, item in enumerate(examples):
        groups[root(index)].append(item)

    target = {kind: sum(x.dataset == kind for x in examples) * test_fraction for kind in KINDS}
    assigned = defaultdict(int)
    ordered = sorted(groups.values(), key=lambda group: hashlib.sha256(
        f"{seed}|{'|'.join(sorted(item.id for item in group))}".encode()).digest())
    ordered.sort(key=len, reverse=True)
    result = []
    for group in ordered:
        increments = {kind: sum(x.dataset == kind for x in group) for kind in KINDS}
        before = sum((assigned[kind] - target[kind]) ** 2 for kind in KINDS)
        after = sum((assigned[kind] + increments[kind] - target[kind]) ** 2 for kind in KINDS)
        split = "test" if after < before else "dev"
        if split == "test":
            for kind, amount in increments.items():
                assigned[kind] += amount
        result.extend(item.model_copy(update={"split": split}) for item in group)
    return sorted(result, key=lambda item: (item.dataset, item.split, item.id))


def semantic_deduplicate(examples, embedder, threshold=.9, batch_size=8):
    import numpy as np

    accepted, rejected = [], []
    if not examples:
        return accepted, rejected
    vectors = np.empty((len(examples), embedder.cfg.dimension), dtype=np.float32)
    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        encoded = embedder.encode([item.question for item in batch], "paraphrase")
        for item, vector in zip(batch, encoded, strict=True):
            if any(np.any(vectors[i:min(len(accepted), i + 256)] @ vector >= threshold)
                   for i in range(0, len(accepted), 256)):
                rejected.append(item)
                continue
            vectors[len(accepted)] = vector
            accepted.append(item)
    return accepted, rejected


def export_dataset(out, examples, cfg, corpus_sha, semantic_embedder=None):
    accepted, duplicate = deduplicate(examples)
    semantic = []
    if semantic_embedder is not None:
        accepted, semantic = semantic_deduplicate(accepted, semantic_embedder)
    rows = split_examples(accepted, cfg.seed, cfg.test_fraction)
    for kind in KINDS:
        for partition in ("dev", "test"):
            write_jsonl(out / kind / f"{partition}.jsonl",
                        (x for x in rows if x.dataset == kind and x.split == partition))
    counts = {kind: {part: sum(x.dataset == kind and x.split == part for x in rows)
                     for part in ("dev", "test")} for kind in KINDS}
    write_json(out / "manifest.json", {"counts": counts, "seed": cfg.seed, "corpus_sha256": corpus_sha,
                                     "version": fingerprint([x.model_dump(mode="json") for x in rows]),
                                     "rejected_duplicates": [x.id for x in duplicate],
                                     "semantic_deduplication": ({"model": semantic_embedder.cfg.model,
                                                                 "revision": semantic_embedder.cfg.revision,
                                                                 "threshold": .9,
                                                                 "rejected": [x.id for x in semantic]}
                                                                if semantic_embedder is not None else None)})
    return counts


def sample_groups(chunks, seed, kind, count):
    from .retrieval import BM25

    rng = random.Random(f"{seed}/{kind}")
    per_doc = {}
    for chunk in chunks:
        if len(chunk.text) >= 140:
            per_doc.setdefault(chunk.doc_id, []).append(chunk)
    eligible = sorted(per_doc)
    retrieval = BM25([per_doc[key][0] for key in eligible]) if kind in {"multihopqa", "retrievalqa"} else None
    for _ in range(count):
        lead = rng.choice(per_doc[rng.choice(eligible)])
        neighbors = []
        if retrieval:
            neighbors = [hit.chunk for hit in retrieval.search(lead.title + " " + lead.text[:180], 6)
                         if hit.chunk.doc_id != lead.doc_id][:3]
        if kind == "multihopqa" and not neighbors:
            neighbors.append(per_doc[rng.choice(eligible)][0])
        yield [lead, *neighbors]


async def generate(llm, chunks_path, out, cfg, count, corpus_sha, load_embedder=None):
    chunks = list(read_jsonl(chunks_path, Chunk))
    source_ids = {chunk.doc_id for chunk in chunks}
    accepted, log = [], []
    log_file = out / "generation.jsonl"
    seen = {}
    if log_file.exists():
        seen = {row["attempt_id"]: row for row in read_jsonl(log_file)}
        log = list(seen.values())
    gen, val = cfg.generator, cfg.validator
    generator = llm.aliases[gen].identity()
    validator = llm.aliases[val].identity()
    if (generator["endpoint"], generator["model"]) == (validator["endpoint"], validator["model"]):
        raise ValueError("Генератор и валидатор должны быть разными LLM")
    for kind in KINDS:
        for i, group in enumerate(sample_groups(chunks, cfg.seed, kind, count)):
            pool = {chunk.chunk_id: chunk.model_copy(update={"text": chunk.text[:1700]}) for chunk in group}
            generation_prompt = prompt(f"generate_{kind}")
            validation_prompt = prompt("validate")
            attempt_id = str(uuid.uuid5(uuid.NAMESPACE_URL, fingerprint([
                corpus_sha, kind, i, list(pool), generator, validator, generation_prompt, validation_prompt,
                "dataset-protocol-v2"
            ])))
            if attempt_id in seen:
                row = seen[attempt_id]
                if row["accepted"]:
                    accepted.append(Example.model_validate(row["example"]))
                continue
            context = [{"chunk_id": ch.chunk_id, "doc_id": ch.doc_id, "title": ch.title, "text": ch.text[:1700]}
                       for ch in group]
            draft = None
            usage = Usage()
            row = {"attempt_id": attempt_id, "dataset": kind, "accepted": False, "source_ids": list(pool)}
            try:
                draft = await llm.complete(gen, generation_prompt,
                                           {"dataset": kind, "sources": context, "variant": i % 5},
                                           usage, Draft, temperature=.7, max_tokens=4096, top_p=.95)
                if kind == "hallucinationqa" and draft.label != (
                    "false_premise", "cross_universe", "invented_entity", "insufficient", "answerable"
                )[i % 5]:
                    raise ValueError("Категория HallucinationQA не соответствует запрошенной")
                provenance = {"generator": generator, "validator": validator,
                              "expected_behavior": expected_behavior(draft.label),
                              "generation_prompt_sha256": fingerprint(generation_prompt),
                              "validation_prompt_sha256": fingerprint(validation_prompt),
                              "date": datetime.now(timezone.utc).date().isoformat(),
                              "temperature": .7, "top_p": .95, "max_tokens": 4096,
                              "corpus_sha256": corpus_sha, "manual_review": "pending"}
                example = as_example(kind, draft, pool, provenance, source_ids)
                review = await llm.complete(val, validation_prompt,
                                            {"candidate": example.model_dump(exclude={"provenance"}),
                                             "sources": context}, usage, Review)
                row["review"] = review.model_dump()
                row["question"] = draft.question
                if all((review.accepted, review.unambiguous, review.evidence_correct, review.dataset_fit,
                        kind != "multihopqa" or review.needs_multiple_sources)):
                    accepted.append(example)
                    row.update(accepted=True, example=example.model_dump(mode="json"))
                else:
                    row["reason"] = review.reason
            except (ValueError, InvalidLLMOutput) as exc:
                from pydantic import ValidationError
                row["reason"] = (f"Schema validation: {exc.error_count()} issues"
                                 if isinstance(exc, ValidationError) else str(exc))
                if draft:
                    row["question"] = draft.question
            row["usage"] = vars(usage)
            log.append(row)
            write_jsonl(log_file, log)
    embedder = load_embedder() if load_embedder is not None and accepted else None
    return export_dataset(out, accepted, cfg, corpus_sha, embedder)
