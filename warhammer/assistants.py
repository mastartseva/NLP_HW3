import asyncio
import time
from dataclasses import dataclass

from pydantic import BaseModel, Field

from .core import Answer, Hit, Response
from .llm import InvalidLLMOutput, Usage, prompt
from .retrieval import fuse


@dataclass(frozen=True)
class AssistantSpec:
    name: str
    model: str
    search: str | None


REGISTRY = {
    "baseline-groq": AssistantSpec("GPT-OSS Baseline", "groq", None),
    "baseline-cloudru": AssistantSpec("GigaChat 4 Baseline", "cloudru", None),
    "naive": AssistantSpec("Naive RAG", "groq", "dense"),
    "hybrid": AssistantSpec("Hybrid RAG", "groq", "hybrid"),
    "reranking": AssistantSpec("Reranking RAG", "groq", "reranking"),
    "multihop": AssistantSpec("Multi-Hop Agentic RAG", "groq", "multihop"),
    "corrective": AssistantSpec("Corrective RAG", "groq", "corrective"),
}
OPTIONAL = {"baseline-ollama": AssistantSpec("Qwen2.5 3B Baseline", "ollama", None)}


class Rank(BaseModel):
    id: int = Field(ge=1)
    score: int = Field(ge=0, le=3)


class Ranking(BaseModel):
    candidates: list[Rank]


class Hop(BaseModel):
    done: bool
    next_query: str = Field(max_length=280)
    bridge: str = Field(max_length=430)
    anchor: str = Field(default="", max_length=100)


class ContextCheck(BaseModel):
    sufficient: bool
    next_query: str = Field(max_length=280)
    reason: str = Field(max_length=430)


class Verification(BaseModel):
    supported: bool
    revised: Answer


def context_payload(rows):
    return [{"id": i, "title": item.chunk.title, "text": item.chunk.text}
            for i, item in enumerate(rows, 1)]


def citation_validator(size):
    def validate(reply):
        if len(set(reply.citations)) != len(reply.citations) or any(
            not 1 <= ref <= size for ref in reply.citations
        ):
            raise InvalidLLMOutput("Ответ содержит некорректные номера цитат")
        if size and not reply.abstained and not reply.citations:
            raise InvalidLLMOutput("Ответ по корпусу требует хотя бы одну цитату")
    return validate


class Assistant:
    def __init__(self, name, llm, retrieval, cfg):
        self.name = name
        self.spec = (REGISTRY | OPTIONAL)[name]
        self.llm = llm
        self.retrieval = retrieval
        self.cfg = cfg

    async def answer(self, question: str) -> Response:
        question = question.strip()
        if not 1 <= len(question) <= 600:
            raise ValueError("Длина вопроса должна быть от 1 до 600 символов")
        start = time.perf_counter()
        usage = Usage()
        queries, retrieved, context, diagnostics = [], [], [], {}
        if self.spec.search is None:
            answer = await self.llm.complete(self.spec.model, prompt("baseline"), {"question": question},
                                             usage, Answer, validate=citation_validator(0))
        else:
            retrieved, queries, diagnostics = await self.retrieve(question, usage)
            context = self.fit_context(retrieved)
            answer = await self.generate(question, context, usage)
            if self.spec.search == "corrective" and context:
                answer, verified = await self.verify(question, answer, context, usage)
                diagnostics["verified_initial_answer"] = verified
        sources = [context[index - 1].chunk for index in answer.citations]
        return Response(assistant_id=self.name, question=question, answer=answer.answer,
                        abstained=answer.abstained, retrieved=retrieved, context=context, sources=sources,
                        queries=queries, diagnostics=diagnostics, latency=time.perf_counter() - start,
                        **vars(usage))

    async def retrieve(self, question, usage):
        mode = self.spec.search
        depth = self.cfg.rank_depth
        if mode == "dense":
            return await asyncio.to_thread(self.retrieval.dense, question, depth), [question], {}
        initial = await self.hybrid(question)
        if mode == "hybrid":
            return initial, [question], {}
        if mode == "reranking":
            return await self.rerank(question, initial, usage), [question], {}
        if mode == "multihop":
            return await self.multi_hop(question, initial, usage)
        if mode == "corrective":
            return await self.correct(question, initial, usage)
        raise ValueError(f"Неизвестный режим {mode}")

    async def hybrid(self, query):
        return await asyncio.to_thread(self.retrieval.hybrid, query, self.cfg.rank_depth)

    def fit_context(self, hits):
        chosen = []
        remaining = self.cfg.context_chars
        for hit in hits[:self.cfg.top_k]:
            remaining -= len(hit.chunk.title) + 24
            if remaining <= 0:
                break
            text = hit.chunk.text[:remaining]
            if text:
                chunk = hit.chunk.model_copy(update={"text": text, "char_end": hit.chunk.char_start + len(text)})
                chosen.append(hit.model_copy(update={"chunk": chunk}))
                remaining -= len(text)
        return chosen

    async def generate(self, question, context, usage):
        if not context:
            return Answer(answer="В корпусе недостаточно данных для ответа.", abstained=True)
        return await self.llm.complete(self.spec.model, prompt("grounded"),
                                       {"question": question, "context": context_payload(context)},
                                       usage, Answer, validate=citation_validator(len(context)))

    async def rerank(self, question, hits, usage):
        candidates = hits[:self.cfg.rerank_candidates]
        if not candidates:
            return hits
        payload = context_payload(candidates)
        for item in payload:
            item["text"] = item["text"][:self.cfg.rerank_excerpt_chars]

        def valid(ranking):
            if sorted(item.id for item in ranking.candidates) != list(range(1, len(candidates) + 1)):
                raise InvalidLLMOutput("Реранкер вернул пропущенные, повторные или неизвестные id")

        ranking = await self.llm.complete(self.spec.model, prompt("rerank"),
                                          {"question": question, "candidates": payload}, usage, Ranking,
                                          max_tokens=700, validate=valid)
        scores = sorted(ranking.candidates, key=lambda item: (-item.score, item.id))
        ranked = [candidates[item.id - 1].model_copy(update={
            "scores": {**candidates[item.id - 1].scores, "reranker": float(item.score)}
        }) for item in scores]
        return ranked + hits[len(candidates):]

    async def multi_hop(self, question, initial, usage):
        queries, steps, lists = [question], [], [initial]
        merged = initial
        latest = initial
        for _ in range(self.cfg.max_hops - 1):
            context = context_payload(self.fit_context(latest))
            step = await self.llm.complete(self.spec.model, prompt("hop"),
                                           {"question": question, "queries": queries, "context": context,
                                            "previous_steps": steps}, usage, Hop, max_tokens=500)
            next_query = step.next_query.strip()
            anchor = step.anchor.strip()
            observed = bool(anchor) and any(anchor.casefold() in f"{part['title']} {part['text']}".casefold()
                                             for part in context)
            if next_query and observed and anchor.casefold() not in next_query.casefold():
                next_query = f"{anchor} {next_query}"
            steps.append({**step.model_dump(), "anchor_observed": observed})
            if step.done or not next_query or next_query.casefold() in {q.casefold() for q in queries}:
                break
            queries.append(next_query)
            latest = await self.hybrid(next_query)
            lists.append(latest)
            merged = fuse(lists, self.cfg.rank_depth, self.cfg.rrf_c)
        return merged, queries, {"hops": steps}

    async def correct(self, question, initial, usage):
        check = await self.llm.complete(self.spec.model, prompt("context_check"),
                                        {"question": question, "context": context_payload(self.fit_context(initial))},
                                        usage, ContextCheck, max_tokens=500)
        queries, merged = [question], initial
        rewrite = check.next_query.strip()
        if not check.sufficient and rewrite and rewrite.casefold() != question.casefold():
            queries.append(rewrite)
            second = await self.hybrid(rewrite)
            merged = fuse([initial, second], self.cfg.rank_depth, self.cfg.rrf_c)
        return merged, queries, {"context_check": check.model_dump()}

    async def verify(self, question, draft, context, usage):
        def validate(verification):
            if not verification.supported:
                citation_validator(len(context))(verification.revised)

        result = await self.llm.complete(self.spec.model, prompt("verify"),
                                         {"question": question, "context": context_payload(context),
                                          "draft": draft.model_dump()}, usage, Verification, validate=validate)
        return (draft if result.supported else result.revised), result.supported
