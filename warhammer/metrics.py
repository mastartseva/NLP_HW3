import math
import re
from collections import Counter

from pydantic import BaseModel, Field, model_validator

from .assistants import context_payload
from .datasets import read_literal
from .llm import InvalidLLMOutput, Usage, prompt
from .retrieval import terms


def exact_match(answer, references):
    guess = terms(answer)
    return int(any(guess == terms(ref) for ref in references))


def ratio(a, b):
    return a / b if b else None


def f1(precision, recall):
    if precision is None or recall is None:
        return None
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.


def token_f1(answer, references):
    guess = Counter(terms(answer))
    values = []
    for ref in references:
        truth = Counter(terms(ref))
        overlap = sum((guess & truth).values())
        values.append(2 * overlap / (sum(truth.values()) + sum(guess.values()))
                      if truth or guess else 1.)
    return max(values, default=0.)


def retrieval_metrics(ranked, gold, ks=(1, 3, 5, 10)):
    gold = set(gold)
    if not gold:
        return {}
    deduped = list(dict.fromkeys(ranked))
    relevance = [item in gold for item in deduped]
    result = {"mrr": next((1 / i for i, relevant in enumerate(relevance, 1) if relevant), 0.)}
    for k in ks:
        count = sum(relevance[:k])
        dcg = sum(1 / math.log2(i + 1) for i, relevant in enumerate(relevance[:k], 1) if relevant)
        ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(gold)) + 1))
        result.update({f"recall@{k}": count / len(gold), f"precision@{k}": count / k,
                       f"ndcg@{k}": dcg / ideal})
    return result


NUMBER = re.compile(r"(?<![\w/.,])[-+−]?\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?(?![\w/]|[.,]\d)")


# Standalone Roman ordinals also occur in the corpus, e.g. X for the Tenth Legion.
ROMAN_ANSWER = re.compile(
    r"^\s*(?:(?i:ответ)\s*[:—-]\s*)?(?P<number>[IVXLCDM]+)"
    r"(?=\s*[.!]?\s*$|[-‑](?i:й|ый|ой)\b|\s+(?i:легион|поход|век|номер)\b)"
)
ANSWER_MARKER = re.compile(r"\b(?i:ответ)\s*[:—–-]\s*(?=[+−-]?\d|[IVXLCDM]+\b)")


def numeric_value(answer):
    # Prefer an explicit answer over numbers in the preamble.
    clean = answer.replace("**", "").replace("`", "")
    start = 0
    for marker in ANSWER_MARKER.finditer(clean):
        start = marker.end()
    clean = clean[start:]
    roman = ROMAN_ANSWER.match(clean)
    if roman:
        try:
            return read_literal(roman["number"]), clean[roman.end():].strip()
        except ValueError:
            pass
    match = NUMBER.search(clean)
    if match:
        value = re.sub(r"\s", "", match[0]).replace(",", ".").replace("−", "-")
        try:
            parsed = float(value)
        except ValueError:
            return None, clean
        if math.isfinite(parsed):
            return parsed, clean[match.end():].strip()
    return None, clean


def has_unit(suffix, expected):
    expected = expected.casefold().replace("ё", "е")
    variants = [term.strip() for term in expected.split("|")]
    suffix = suffix.casefold().replace("ё", "е")
    return any(re.match(rf"^\s*{re.escape(term)}(?:\b|$|(?=\W))", suffix) for term in variants if term)


class Judgment(BaseModel):
    correctness: int = Field(ge=0, le=1)
    completeness: float = Field(ge=0, le=1)
    answer_relevance: float = Field(ge=0, le=1)
    supported_claims: int = Field(ge=0)
    unsupported_claims: int = Field(ge=0)
    contradicted_claims: int = Field(ge=0)
    hallucination: bool
    correct_abstention: bool
    false_premise_detected: bool
    matched_points: list[int] = Field(default_factory=list)
    extra_points: int = Field(default=0, ge=0)
    explanation: str = Field(min_length=1, max_length=1200)

    @model_validator(mode="after")
    def check_claims(self):
        if self.contradicted_claims > self.unsupported_claims:
            raise ValueError("Противоречащие утверждения входят в неподтверждённые")
        if len(self.matched_points) != len(set(self.matched_points)):
            raise ValueError("Повторный номер факта")
        return self


async def judge(llm, alias, example, response, usage: Usage):
    parts = [prompt("judge_common"), prompt(f"judge_{example.dataset}")]
    payload = {
        "question": example.question, "gold_answer": example.gold_answer, "aliases": example.aliases,
        "gold_evidence": [item.quote for item in example.evidence], "label": example.label,
        "expected_behavior": example.provenance.get("expected_behavior"),
        "should_abstain": example.should_abstain, "gold_points": example.gold_points,
        "gold_number": example.gold_number, "unit": example.unit, "tolerance": example.tolerance,
        "abstained": response.abstained, "answer": response.answer,
        "actual_context": context_payload(response.context),
    }

    def check(result):
        if any(not 1 <= index <= len(example.gold_points) for index in result.matched_points):
            raise InvalidLLMOutput("Судья указал неизвестный номер эталонного факта")

    return await llm.complete(alias, "\n".join(parts), payload, usage, Judgment, max_tokens=2048, validate=check)


def score(example, response, verdict=None, has_retrieval=False):
    refs = [example.gold_answer, *example.aliases]
    result = {}
    if example.dataset in {"factqa", "retrievalqa", "multihopqa"}:
        result.update(em=exact_match(response.answer, refs), token_f1=token_f1(response.answer, refs))
    if has_retrieval:
        for label, attr in [("doc", "doc_id"), ("chunk", "chunk_id")]:
            gold = getattr(example, f"gold_{label}_ids")
            ranking = [getattr(hit.chunk, attr) for hit in response.retrieved]
            result.update({f"{label}_{key}": value for key, value in retrieval_metrics(ranking, gold).items()})
    correction = example.provenance.get("expected_behavior") == "correct"
    if example.dataset == "hallucinationqa" and not correction:
        expected, predicted = example.should_abstain, response.abstained
        result.update(abstention_tp=int(expected and predicted), abstention_fp=int(not expected and predicted),
                      abstention_fn=int(expected and not predicted))
    if example.dataset == "multihopqa" and has_retrieval:
        retrieved = {hit.chunk.chunk_id: hit.chunk.text for hit in response.context}
        covered = sum(item.quote in retrieved.get(item.chunk_id, "") for item in example.evidence)
        quote_hits = sum(any(item.quote in text for text in retrieved.values()) for item in example.evidence)
        result.update(evidence_recall=covered / len(example.evidence),
                      joint_evidence_recall=int(covered == len(example.evidence)),
                      context_quote_recall=quote_hits / len(example.evidence),
                      all_context_quotes=int(quote_hits == len(example.evidence)))
    if example.dataset == "numericqa":
        number, suffix = numeric_value(response.answer) if not response.abstained else (None, "")
        error = abs(number - example.gold_number) if number is not None else None
        result.update(numeric_em=int(error is not None and error <= example.tolerance + 1e-12),
                      numeric_extraction=int(number is not None))
        if error is not None:
            result["mae"] = error
        if example.unit:
            result["unit_accuracy"] = int(number is not None and has_unit(suffix, example.unit))
    if verdict:
        result.update(accuracy=verdict.correctness, completeness=verdict.completeness,
                      answer_relevance=verdict.answer_relevance)
        total = verdict.supported_claims + verdict.unsupported_claims
        if total:
            result["unsupported_claim_rate"] = verdict.unsupported_claims / total
            if has_retrieval and response.context:
                result["faithfulness"] = verdict.supported_claims / total
        if example.dataset == "hallucinationqa":
            result["hallucination_rate"] = int(verdict.hallucination)
            if example.label == "false_premise":
                result["false_premise_detection_accuracy"] = int(verdict.false_premise_detected)
            if example.label == "answerable":
                result["answerable_control_accuracy"] = verdict.correctness
            if example.should_abstain and not correction:
                result["correct_abstention_rate"] = int(verdict.correct_abstention)
        if example.dataset == "multihopqa":
            correct = len(verdict.matched_points)
            recall = correct / len(example.gold_points)
            precision = ratio(correct, correct + verdict.extra_points) or 0.
            result.update(point_precision=precision, point_recall=recall, point_f1=f1(precision, recall))
    return result
